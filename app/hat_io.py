#!/usr/bin/env python3
"""Coralboard Sensor HAT & Board I/O controller.

Controls:
- HAT RGB status LEDs (/sys/class/leds/{red,green,blue}:status)
- Board NPU activity LED (/sys/class/leds/blue:disk-activity)
- HAT MLT-9650 active buzzer (gpiochip0 line 6, BUZZERn, Active-Low)
- HAT Dual PDM microphones (ALSA hw:0,0, S32_LE, 16 kHz, stereo)
- Board User Button (/dev/input/event0, gpio-keys)
"""

from __future__ import annotations

import ctypes
import fcntl
import math
import os
import queue
import select
import struct
import subprocess
import threading
import time
from typing import Callable, Optional

import numpy as np

# Linux GPIO v1 character device ioctl constants (uapi/linux/gpio.h)
GPIOHANDLE_REQUEST_OUTPUT = 0x02
GPIO_GET_LINEHANDLE_IOCTL = 0xC16CB403
GPIOHANDLE_SET_LINE_VALUES_IOCTL = 0xC040B409
GPIOHANDLE_MAX = 64


class _GpioHandleRequest(ctypes.Structure):
    _fields_ = [
        ("lineoffsets", ctypes.c_uint32 * GPIOHANDLE_MAX),
        ("flags", ctypes.c_uint32),
        ("default_values", ctypes.c_uint8 * GPIOHANDLE_MAX),
        ("consumer_label", ctypes.c_char * 32),
        ("lines", ctypes.c_uint32),
        ("fd", ctypes.c_int),
    ]


class _GpioHandleData(ctypes.Structure):
    _fields_ = [("values", ctypes.c_uint8 * GPIOHANDLE_MAX)]


RGB_COLORS = {
    "off": (0, 0, 0),
    "red": (1, 0, 0),
    "green": (0, 1, 0),
    "blue": (0, 0, 1),
    "yellow": (1, 1, 0),
    "cyan": (0, 1, 1),
    "magenta": (1, 0, 1),
    "white": (1, 1, 1),
}

BUZZER_PATTERNS = {
    "rock": [(0.045, 0.0)],
    "paper": [(0.035, 0.050), (0.035, 0.0)],
    "scissor": [(0.028, 0.042), (0.028, 0.042), (0.028, 0.0)],
    "wake": [(0.045, 0.045), (0.065, 0.0)],
    "sentiment_pos": [(0.035, 0.040), (0.035, 0.040), (0.060, 0.0)],
    "sentiment_neg": [(0.110, 0.060), (0.110, 0.0)],
    "sentiment_neu": [(0.045, 0.0)],
    "npu": [(0.022, 0.035), (0.045, 0.0)],
    "cpu": [(0.085, 0.0)],
    "toggle": [(0.030, 0.0)],
    "budget_over": [(0.060, 0.060), (0.060, 0.0)],
    "alert": [(0.060, 0.060), (0.060, 0.0)],
}


def _write_sysfs(path: str, value: str) -> bool:
    try:
        with open(path, "w", encoding="ascii") as f:
            f.write(value)
        return True
    except OSError:
        return False


class RGBLedController:
    """Controls the Sensor HAT RGB LEDs and optional board NPU indicator LED."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._paths = {
            "r": "/sys/class/leds/red:status",
            "g": "/sys/class/leds/green:status",
            "b": "/sys/class/leds/blue:status",
        }
        self._npu_led_path = "/sys/class/leds/blue:disk-activity"
        self._state = {"r": 0, "g": 0, "b": 0, "color": "off", "npu_led": 0}
        self._override_until = 0.0
        self._override_color: Optional[str] = None
        self._manual_lock_until = 0.0

        # Disable kernel triggers so software owns LED state cleanly.
        for base in list(self._paths.values()) + [self._npu_led_path]:
            _write_sysfs(f"{base}/trigger", "none")

        self.set_color("off", force=True)

    def _apply_rgb(self, r: int, g: int, b: int, color_name: str) -> None:
        _write_sysfs(f"{self._paths['r']}/brightness", "1" if r else "0")
        _write_sysfs(f"{self._paths['g']}/brightness", "1" if g else "0")
        _write_sysfs(f"{self._paths['b']}/brightness", "1" if b else "0")
        self._state["r"] = 1 if r else 0
        self._state["g"] = 1 if g else 0
        self._state["b"] = 1 if b else 0
        self._state["color"] = color_name

    def set_color(self, color: str, force: bool = False) -> None:
        color = color.lower()
        rgb = RGB_COLORS.get(color, (0, 0, 0))
        now = time.monotonic()
        with self._lock:
            if not force and (now < self._override_until or now < self._manual_lock_until):
                return
            self._apply_rgb(rgb[0], rgb[1], rgb[2], color)

    def set_manual_color(self, color: str, hold_seconds: float = 10.0) -> None:
        """Hold a manual color (for dashboard control or webcam RGB verification)."""
        color = color.lower()
        rgb = RGB_COLORS.get(color, (0, 0, 0))
        with self._lock:
            if hold_seconds <= 0:
                self._manual_lock_until = 0.0
            else:
                self._manual_lock_until = time.monotonic() + hold_seconds
                self._apply_rgb(rgb[0], rgb[1], rgb[2], color)

    def clear_manual_lock(self) -> None:
        with self._lock:
            self._manual_lock_until = 0.0

    def flash(self, color: str, duration: float = 0.25) -> None:
        color = color.lower()
        rgb = RGB_COLORS.get(color, (1, 1, 1))
        with self._lock:
            self._override_color = color
            self._override_until = time.monotonic() + duration
            self._apply_rgb(rgb[0], rgb[1], rgb[2], color)

    def set_npu_indicator(self, active: bool) -> None:
        val = 1 if active else 0
        with self._lock:
            if self._state["npu_led"] != val:
                _write_sysfs(f"{self._npu_led_path}/brightness", str(val))
                self._state["npu_led"] = val

    def is_recently_active(self, margin_sec: float = 0.6) -> bool:
        with self._lock:
            return self._sounding or ((time.monotonic() - self._last_beep_ts) < margin_sec)

    def get_state(self) -> dict:
        with self._lock:
            now = time.monotonic()
            return {
                "r": self._state["r"],
                "g": self._state["g"],
                "b": self._state["b"],
                "color": self._state["color"],
                "npu_led": self._state["npu_led"],
                "manual_locked": now < self._manual_lock_until,
            }

    def close(self) -> None:
        self.set_color("off", force=True)
        _write_sysfs(f"{self._npu_led_path}/brightness", "0")


class ActiveBuzzerController:
    """Controls HAT MLT-9650 active buzzer (gpiochip0 line 6, Active-Low)."""

    def __init__(self, muted: bool = False, chip_path: str = "/dev/gpiochip0", line: int = 6) -> None:
        self._muted = muted
        self._chip_path = chip_path
        self._line = line
        self._lock = threading.Lock()
        self._queue: queue.Queue[dict] = queue.Queue(maxsize=8)
        self._stop = threading.Event()
        self._line_fd: Optional[int] = None
        self._available = False
        self._sounding = False
        self._last_pattern = "none"
        self._beep_count = 0
        self._last_beep_ts = 0.0
        self._recent_events: list[dict] = []

        self._open_gpio()
        self._thread = threading.Thread(target=self._worker, name="hat-buzzer", daemon=True)
        self._thread.start()

    def _open_gpio(self) -> None:
        try:
            chip_fd = os.open(self._chip_path, os.O_RDWR)
            try:
                req = _GpioHandleRequest()
                req.lineoffsets[0] = self._line
                req.flags = GPIOHANDLE_REQUEST_OUTPUT
                # Active-Low: 1 = OFF, 0 = ON
                req.default_values[0] = 1
                req.consumer_label = b"coral-hat-buzzer"
                req.lines = 1
                fcntl.ioctl(chip_fd, GPIO_GET_LINEHANDLE_IOCTL, req)
                self._line_fd = req.fd
                self._available = True
            finally:
                os.close(chip_fd)
        except OSError:
            self._available = False
            self._line_fd = None

    def _set_active(self, on: bool) -> None:
        if self._line_fd is None:
            return
        data = _GpioHandleData()
        # Active-Low: 0 turns MLT-9650 ON, 1 turns it OFF
        data.values[0] = 0 if on else 1
        try:
            fcntl.ioctl(self._line_fd, GPIOHANDLE_SET_LINE_VALUES_IOCTL, data)
        except OSError:
            pass

    def _worker(self) -> None:
        while not self._stop.is_set():
            try:
                item = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue

            kind = item.get("kind", "pattern")
            try:
                with self._lock:
                    self._sounding = True
                if kind == "count":
                    n = int(item.get("n", 0))
                    cb = item.get("on_pulse")
                    if n <= 0:
                        if cb:
                            cb(True)
                        if not self._muted:
                            self._set_active(True)
                        time.sleep(0.14)
                        self._set_active(False)
                        if cb:
                            cb(False)
                    else:
                        for idx in range(n):
                            if self._stop.is_set():
                                break
                            if cb:
                                cb(True)
                            if not self._muted:
                                self._set_active(True)
                            time.sleep(0.075)
                            self._set_active(False)
                            if cb:
                                cb(False)
                            with self._lock:
                                self._last_beep_ts = time.monotonic()
                            if idx + 1 < n:
                                # Pause longer after every group of 5 so humans can easily count 6..25
                                gap = 0.36 if ((idx + 1) % 5 == 0) else 0.145
                                time.sleep(gap)
                else:
                    pattern_name = item.get("pattern", "toggle")
                    steps = BUZZER_PATTERNS.get(pattern_name, BUZZER_PATTERNS["toggle"])
                    for on_s, off_s in steps:
                        if self._stop.is_set() or self._muted:
                            break
                        self._set_active(True)
                        time.sleep(on_s)
                        self._set_active(False)
                        if off_s > 0:
                            time.sleep(off_s)
            finally:
                self._set_active(False)
                with self._lock:
                    self._sounding = False
                    self._last_beep_ts = time.monotonic()

    def play(self, pattern_name: str, force_unmuted: bool = False) -> bool:
        with self._lock:
            if self._muted and not force_unmuted:
                return False
            # Never queue overlapping beeps or spam rapid bursts
            if self._sounding or not self._queue.empty():
                return False
            now = time.monotonic()
            min_gap = 0.35 if force_unmuted else 1.5
            if (now - self._last_beep_ts) < min_gap:
                return False
            self._last_beep_ts = now
            self._last_pattern = pattern_name
            self._beep_count += 1
            self._recent_events.append({"pattern": pattern_name, "ts": round(time.time(), 1)})
            if len(self._recent_events) > 5:
                self._recent_events.pop(0)
        try:
            self._queue.put_nowait({"kind": "pattern", "pattern": pattern_name})
            return True
        except queue.Full:
            return False

    def play_count(self, n: int, on_pulse: Optional[Callable[[bool], None]] = None) -> bool:
        """Beep exact count n times (capped at 10 to prevent noise spam) with LED sync."""
        n = max(0, min(int(n), 10))
        with self._lock:
            if self._sounding or not self._queue.empty():
                return False
            self._last_beep_ts = time.monotonic()
            self._last_pattern = f"count:{n}"
            self._beep_count += max(1, n)
            self._recent_events.append({"pattern": f"count:{n}", "ts": round(time.time(), 1)})
            if len(self._recent_events) > 5:
                self._recent_events.pop(0)
        try:
            self._queue.put_nowait({"kind": "count", "n": n, "on_pulse": on_pulse})
            return True
        except queue.Full:
            return False

    def _drain_queue(self) -> None:
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def set_muted(self, muted: bool) -> None:
        with self._lock:
            self._muted = bool(muted)
        if muted:
            self._drain_queue()
            self._set_active(False)

    def toggle_mute(self) -> bool:
        with self._lock:
            self._muted = not self._muted
            muted = self._muted
        if muted:
            self._drain_queue()
            self._set_active(False)
        return muted

    def is_recently_active(self, margin_sec: float = 0.6) -> bool:
        with self._lock:
            return self._sounding or ((time.monotonic() - self._last_beep_ts) < margin_sec)

    def get_state(self) -> dict:
        with self._lock:
            return {
                "available": self._available,
                "muted": self._muted,
                "sounding": self._sounding,
                "last_pattern": self._last_pattern,
                "beep_count": self._beep_count,
                "recent_events": list(self._recent_events),
            }

    def close(self) -> None:
        self._stop.set()
        self._set_active(False)
        if self._line_fd is not None:
            try:
                os.close(self._line_fd)
            except OSError:
                pass
            self._line_fd = None


class DualPDMMicMonitor:
    """Streams stereo 16 kHz S32_LE audio from HAT dual PDM mics (hw:0,0)."""

    def __init__(
        self,
        device: str = "hw:0,0",
        sample_rate: int = 16000,
        on_clap: Optional[Callable[[float], None]] = None,
        is_suppressed_fn: Optional[Callable[[], bool]] = None,
    ) -> None:
        self._device = device
        self._sample_rate = sample_rate
        self._on_clap = on_clap
        self._is_suppressed = is_suppressed_fn
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._state = {
            "available": False,
            "left_dbfs": -80.0,
            "right_dbfs": -80.0,
            "peak_dbfs": -80.0,
            "noise_floor_dbfs": -60.0,
            "clap_count": 0,
            "last_clap_ts": 0.0,
        }
        self._thread = threading.Thread(target=self._reader_loop, name="hat-pdm-mic", daemon=True)
        self._thread.start()

    def _reader_loop(self) -> None:
        # 50 ms chunk: 800 frames * 2 channels * 4 bytes (S32_LE) = 6400 bytes
        chunk_frames = int(self._sample_rate * 0.05)
        chunk_bytes = chunk_frames * 2 * 4
        cmd = [
            "arecord",
            "-D",
            self._device,
            "-f",
            "S32_LE",
            "-r",
            str(self._sample_rate),
            "-c",
            "2",
            "-t",
            "raw",
            "-q",
        ]
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=chunk_bytes,
            )
        except OSError:
            return

        with self._lock:
            self._state["available"] = True

        # PDM mic DC offset removal + adaptive ambient noise floor
        noise_floor = -55.0
        last_clap = 0.0
        full_scale = float(2**31)

        while not self._stop.is_set() and self._proc and self._proc.stdout:
            raw = self._proc.stdout.read(chunk_bytes)
            if not raw or len(raw) < 64:
                break
            samples = np.frombuffer(raw, dtype="<i4").reshape(-1, 2).astype(np.float32) / full_scale
            # Remove per-channel DC offset (PDM mics carry a fixed DC bias)
            samples -= samples.mean(axis=0, keepdims=True)
            rms_l = float(np.sqrt(np.mean(samples[:, 0] ** 2)) + 1e-9)
            rms_r = float(np.sqrt(np.mean(samples[:, 1] ** 2)) + 1e-9)
            peak = float(np.max(np.abs(samples)) + 1e-9)

            db_l = max(-80.0, 20.0 * math.log10(rms_l))
            db_r = max(-80.0, 20.0 * math.log10(rms_r))
            db_peak = max(-80.0, 20.0 * math.log10(peak))
            avg_db = 0.5 * (db_l + db_r)

            # Slowly track ambient floor when quiet
            if db_peak < noise_floor + 12.0:
                noise_floor = 0.96 * noise_floor + 0.04 * avg_db

            now = time.monotonic()
            suppressed = bool(self._is_suppressed and self._is_suppressed())
            triggered = False
            # Sharp loud clap >= 26 dB above ambient floor AND above -9 dBFS (ignores typing & buzzer)
            if (
                not suppressed
                and db_peak > max(noise_floor + 26.0, -9.0)
                and (now - last_clap) > 0.9
            ):
                last_clap = now
                triggered = True

            with self._lock:
                self._state["left_dbfs"] = round(db_l, 1)
                self._state["right_dbfs"] = round(db_r, 1)
                self._state["peak_dbfs"] = round(db_peak, 1)
                self._state["noise_floor_dbfs"] = round(noise_floor, 1)
                if triggered:
                    self._state["clap_count"] += 1
                    self._state["last_clap_ts"] = time.time()

            if triggered and self._on_clap is not None:
                try:
                    self._on_clap(db_peak)
                except Exception:
                    pass

        with self._lock:
            self._state["available"] = False

    def is_recently_active(self, margin_sec: float = 0.6) -> bool:
        with self._lock:
            return self._sounding or ((time.monotonic() - self._last_beep_ts) < margin_sec)

    def get_state(self) -> dict:
        with self._lock:
            return dict(self._state)

    def close(self) -> None:
        self._stop.set()
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=1.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None


class UserButtonMonitor:
    """Monitors the Coralboard physical User Button (/dev/input/event0)."""

    # 64-bit Linux struct input_event: tv_sec(q), tv_usec(q), type(H), code(H), value(i)
    _FMT = "<qqHHi"
    _SIZE = struct.calcsize(_FMT)
    _EV_KEY = 1

    def __init__(
        self,
        device: str = "/dev/input/event0",
        on_short_press: Optional[Callable[[], None]] = None,
        on_long_press: Optional[Callable[[], None]] = None,
        long_press_sec: float = 0.8,
    ) -> None:
        self._device = device
        self._on_short = on_short_press
        self._on_long = on_long_press
        self._long_sec = long_press_sec
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._state = {
            "available": os.path.exists(device),
            "pressed": False,
            "short_presses": 0,
            "long_presses": 0,
            "last_event": "none",
        }
        self._thread = threading.Thread(target=self._loop, name="board-button", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        try:
            fd = os.open(self._device, os.O_RDONLY | os.O_NONBLOCK)
        except OSError:
            with self._lock:
                self._state["available"] = False
            return

        press_t0: Optional[float] = None
        try:
            while not self._stop.is_set():
                rlist, _, _ = select.select([fd], [], [], 0.15)
                if not rlist:
                    continue
                try:
                    data = os.read(fd, self._SIZE * 8)
                except BlockingIOError:
                    continue
                except OSError:
                    break

                for off in range(0, len(data) - self._SIZE + 1, self._SIZE):
                    _, _, ev_type, _code, value = struct.unpack_from(self._FMT, data, off)
                    if ev_type != self._EV_KEY:
                        continue
                    if value == 1:  # key down
                        press_t0 = time.monotonic()
                        with self._lock:
                            self._state["pressed"] = True
                    elif value == 0 and press_t0 is not None:  # key up
                        dur = time.monotonic() - press_t0
                        press_t0 = None
                        is_long = dur >= self._long_sec
                        with self._lock:
                            self._state["pressed"] = False
                            if is_long:
                                self._state["long_presses"] += 1
                                self._state["last_event"] = "long_press"
                            else:
                                self._state["short_presses"] += 1
                                self._state["last_event"] = "short_press"
                        cb = self._on_long if is_long else self._on_short
                        if cb is not None:
                            try:
                                cb()
                            except Exception:
                                pass
        finally:
            os.close(fd)

    def is_recently_active(self, margin_sec: float = 0.6) -> bool:
        with self._lock:
            return self._sounding or ((time.monotonic() - self._last_beep_ts) < margin_sec)

    def get_state(self) -> dict:
        with self._lock:
            return dict(self._state)

    def close(self) -> None:
        self._stop.set()
