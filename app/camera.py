#!/usr/bin/env python3
"""Low-latency OV5647 MIPI CSI-2 camera capture using GStreamer appsink.

Captures 640x480 NV12 at 60 fps directly from /dev/video0 without blocking the
inference loop. Keeps the raw NV12 frame (for ultra-fast Y-plane grayscale or
cropped RGB conversion) alongside accurate per-frame capture latency metrics.
"""

from __future__ import annotations

import threading
import time
from typing import Optional, Tuple

import cv2
import gi
import numpy as np

gi.require_version("Gst", "1.0")
from gi.repository import Gst  # noqa: E402

Gst.init(None)


class OV5647Camera:
    """Asynchronous 60fps NV12 capture from the Coralboard OV5647 CSI camera."""

    def __init__(
        self,
        device: str = "/dev/video0",
        width: int = 640,
        height: int = 480,
        fps: int = 60,
    ) -> None:
        self.device = device
        self.width = width
        self.height = height
        self.fps = fps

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

    def start(self) -> None:
        self._warmup_drop = 12  # Drop initial un-exposed ISP frames after start/restart
        # Capture raw NV12 directly in appsink so GStreamer spends 0 ms in CPU videoconvert!
        # Converting NV12 -> BGR in OpenCV (NEON accelerated) is ~1.5 ms, and extracting Y-plane
        # grayscale for the 84x84 Gesture CNN is 0.01 ms (zero-copy slice!).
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
            # Fallback without io-mode=2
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

        with self._lock:
            self._latest_nv12 = nv12
            self._latest_bgr = None  # lazily converted when needed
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
            if not got and self._running and self._latest_ts > 0 and (now - self._latest_ts) > 3.0:
                restart_needed = True
                self._latest_ts = now
            res = (self._latest_nv12, self._latest_seq, self._capture_ms, self._camera_fps)
        if restart_needed:
            print("[CAM] Frame stall detected (>3s) -> restarting OV5647 GStreamer pipeline", flush=True)
            try:
                self.stop()
                time.sleep(0.2)
                self.start()
            except Exception as e:
                print(f"[CAM] Restart failed: {e}", flush=True)
        return res

    def nv12_to_bgr(self, nv12: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(nv12, cv2.COLOR_YUV2BGR_NV12)

    def nv12_to_gray(self, nv12: np.ndarray) -> np.ndarray:
        # Zero-copy view of Y luminance plane (first H rows of NV12)
        return nv12[: self.height, : self.width]

    def stop(self) -> None:
        self._running = False
        if self._pipeline is not None:
            self._pipeline.set_state(Gst.State.NULL)
            self._pipeline = None
