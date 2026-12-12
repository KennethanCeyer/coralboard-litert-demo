#!/usr/bin/env python3
"""Low-latency OV5647 MIPI CSI-2 camera capture using GStreamer appsink.

Captures 640x480 NV12 directly from /dev/video0 without blocking the inference
loop. Configures OV5647 manual exposure + vertical blanking + gentle software
auto-exposure so indoor rooms stay bright and natural after every cold boot.
"""

from __future__ import annotations

import glob
import os
import subprocess
import threading
import time
from typing import Callable, Optional, Tuple

import cv2
import gi
import numpy as np

gi.require_version("Gst", "1.0")
from gi.repository import Gst  # noqa: E402

Gst.init(None)


def _find_ov5647_subdev() -> Optional[str]:
    """Find the /dev/v4l-subdev* node belonging to the ov5647 camera sensor."""
    for name_path in sorted(glob.glob("/sys/class/video4linux/v4l-subdev*/name")):
        try:
            with open(name_path, "r", encoding="utf-8") as f:
                if "ov5647" in f.read().lower():
                    dev_name = os.path.basename(os.path.dirname(name_path))
                    return f"/dev/{dev_name}"
        except OSError:
            continue
    return "/dev/v4l-subdev2" if os.path.exists("/dev/v4l-subdev2") else None


class OV5647Camera:
    """Asynchronous NV12 capture from the Coralboard OV5647 CSI camera with auto-exposure."""

    def __init__(
        self,
        device: str = "/dev/video0",
        width: int = 640,
        height: int = 480,
        fps: int = 60,
        on_restart: Optional[Callable[[], None]] = None,
        on_ae_change: Optional[Callable[[], None]] = None,
    ) -> None:
        self.device = device
        self.width = width
        self.height = height
        self.fps = fps
        self._on_restart = on_restart
        self._on_ae_change = on_ae_change

        self._lock = threading.Lock()
        self._new_frame_evt = threading.Event()
        self._latest_nv12: Optional[np.ndarray] = None
        self._latest_bgr: Optional[np.ndarray] = None
        self._latest_seq = 0
        self._latest_ts = 0.0
        self._capture_ms = 0.0
        self._camera_fps = 0.0
        self._frame_times: list[float] = []
        self._running = False
        self._pipeline = None
        self._warmup_drop = 0

        # OV5647 software auto-exposure state (Astra SDK v2.5.0 manual exposure mode)
        self._subdev = _find_ov5647_subdev()
        self._vblank = 520  # ~34 fps, unlocks exposure up to 996 (vs 500 at 60 fps)
        self._exposure = 720
        self._gain = 92
        self._last_ae_ts = 0.0
        self._ae_busy = False

    def _apply_sensor_exposure(self, init_blanking: bool = False) -> None:
        if not self._subdev:
            return
        try:
            if init_blanking:
                subprocess.run(
                    [
                        "v4l2-ctl",
                        "-d",
                        self._subdev,
                        f"--set-ctrl=auto_exposure=1,gain_automatic=0,vertical_blanking={self._vblank}",
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=2.0,
                )
            subprocess.run(
                [
                    "v4l2-ctl",
                    "-d",
                    self._subdev,
                    f"--set-ctrl=exposure={int(self._exposure)},analogue_gain={int(self._gain)}",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=2.0,
            )
        except Exception:
            pass

    def _maybe_adjust_ae(self, nv12: np.ndarray) -> None:
        now = time.monotonic()
        if not self._subdev or self._ae_busy or (now - self._last_ae_ts) < 1.2:
            return
        self._last_ae_ts = now

        # Fast subsampled center luminance + highlight clipping check (<0.08 ms)
        y_center = nv12[self.height // 6 : (self.height * 5) // 6 : 8, self.width // 6 : (self.width * 5) // 6 : 8]
        mean_y = float(y_center.mean())
        clipped_ratio = float((y_center >= 240).mean())

        new_exp = self._exposure
        new_gain = self._gain
        if clipped_ratio > 0.22 or mean_y > 142.0:
            # Highlights clipping or too bright -> step down gain first, then exposure
            step_scale = 0.72 if clipped_ratio > 0.35 else 0.82
            if new_gain > 32:
                new_gain = max(32, int(new_gain * step_scale))
            else:
                new_exp = max(120, int(new_exp * step_scale))
        elif mean_y < 88.0 and clipped_ratio < 0.12:
            # Too dark (without blowing out highlights) -> raise exposure first, then moderate gain (max 180)
            step_scale = min(1.40, max(1.12, 108.0 / max(mean_y, 16.0)))
            if new_exp < 960:
                new_exp = min(960, int(new_exp * step_scale))
            else:
                new_gain = min(180, int(max(new_gain + 12, new_gain * step_scale)))
        else:
            return

        if new_exp == self._exposure and new_gain == self._gain:
            return

        self._exposure = new_exp
        self._gain = new_gain
        self._ae_busy = True

        def _worker() -> None:
            try:
                self._apply_sensor_exposure(init_blanking=False)
                if self._on_ae_change is not None:
                    self._on_ae_change()
            finally:
                self._ae_busy = False

        threading.Thread(target=_worker, name="ov5647-ae", daemon=True).start()

    def start(self) -> None:
        self._warmup_drop = 15  # Drop initial un-exposed ISP frames after start/restart
        self._subdev = _find_ov5647_subdev()
        # Capture raw NV12 directly in appsink so GStreamer spends 0 ms in CPU videoconvert.
        pipe_str = (
            f"v4l2src device={self.device} io-mode=2 ! "
            f"video/x-raw,format=NV12,width={self.width},height={self.height},framerate={self.fps}/1 ! "
            f"appsink name=sink emit-signals=true drop=true max-buffers=1 sync=false"
        )
        self._pipeline = Gst.parse_launch(pipe_str)
        sink = self._pipeline.get_by_name("sink")
        sink.connect("new-sample", self._on_new_sample)
        ret = self._pipeline.set_state(Gst.State.PLAYING)
        if ret == Gst.StateChangeReturn.FAILURE:
            self._pipeline.set_state(Gst.State.NULL)
            pipe_str = (
                f"v4l2src device={self.device} ! "
                f"video/x-raw,format=NV12,width={self.width},height={self.height},framerate={self.fps}/1 ! "
                f"appsink name=sink emit-signals=true drop=true max-buffers=1 sync=false"
            )
            self._pipeline = Gst.parse_launch(pipe_str)
            sink = self._pipeline.get_by_name("sink")
            sink.connect("new-sample", self._on_new_sample)
            ret = self._pipeline.set_state(Gst.State.PLAYING)
            if ret == Gst.StateChangeReturn.FAILURE:
                raise RuntimeError(f"Failed to start GStreamer pipeline on {self.device}")
        self._running = True
        # Apply bright indoor exposure + blanking right after pipeline enters PLAYING
        threading.Timer(0.25, lambda: self._apply_sensor_exposure(init_blanking=True)).start()

    def _on_new_sample(self, sink) -> Gst.FlowReturn:
        t0 = time.perf_counter()
        sample = sink.emit("pull-sample")
        if sample is None:
            return Gst.FlowReturn.OK
        buf = sample.get_buffer()
        ok, map_info = buf.map(Gst.MapFlags.READ)
        if not ok:
            return Gst.FlowReturn.OK
        try:
            expected = (self.height * 3 // 2) * self.width
            raw = np.frombuffer(map_info.data, dtype=np.uint8)
            if raw.size >= expected:
                nv12 = raw[:expected].reshape((self.height * 3 // 2, self.width)).copy()
            else:
                return Gst.FlowReturn.OK
        finally:
            buf.unmap(map_info)

        if self._warmup_drop > 0:
            self._warmup_drop -= 1
            with self._lock:
                self._latest_ts = time.perf_counter()
            return Gst.FlowReturn.OK

        t1 = time.perf_counter()
        cap_ms = (t1 - t0) * 1000.0
        self._maybe_adjust_ae(nv12)

        with self._lock:
            self._latest_nv12 = nv12
            self._latest_bgr = None
            self._latest_seq += 1
            self._latest_ts = t1
            self._capture_ms = cap_ms
            self._frame_times.append(t1)
            if len(self._frame_times) > 30:
                self._frame_times.pop(0)
            if len(self._frame_times) >= 2:
                span = self._frame_times[-1] - self._frame_times[0]
                if span > 0:
                    self._camera_fps = (len(self._frame_times) - 1) / span
        self._new_frame_evt.set()
        return Gst.FlowReturn.OK

    def get_latest(
        self, wait_timeout: float = 0.1
    ) -> Tuple[Optional[np.ndarray], int, float, float]:
        """Returns (nv12_frame, seq, capture_ms, camera_fps)."""
        got = self._new_frame_evt.wait(timeout=wait_timeout)
        self._new_frame_evt.clear()
        now = time.perf_counter()
        restart_needed = False
        with self._lock:
            if not got and self._running and self._latest_ts > 0 and (now - self._latest_ts) > 3.5:
                restart_needed = True
                self._latest_ts = now
            res = (self._latest_nv12, self._latest_seq, self._capture_ms, self._camera_fps)
        if restart_needed:
            print("[CAM] Frame stall detected (>3.5s) -> restarting OV5647 GStreamer pipeline", flush=True)
            try:
                self.stop()
                time.sleep(0.25)
                self.start()
                if self._on_restart is not None:
                    self._on_restart()
            except Exception as e:
                print(f"[CAM] Restart failed: {e}", flush=True)
        return res

    def nv12_to_bgr(self, nv12: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(nv12, cv2.COLOR_YUV2BGR_NV12)

    def nv12_to_gray(self, nv12: np.ndarray) -> np.ndarray:
        return nv12[: self.height, : self.width]

    def stop(self) -> None:
        self._running = False
        if self._pipeline is not None:
            self._pipeline.set_state(Gst.State.NULL)
            self._pipeline = None
