#!/usr/bin/env python3
"""Coralboard SL2619 — LiteRT Edge Vision + Sensor HAT Live Demo.

Satisfies DevFest Incheon 2026 architecture:
- OV5647 CSI Camera (640x480 NV12 @ 60 fps)
- LiteRT (.tflite INT8) -> TOSA MLIR -> Torq Compiler (.vmfb) -> Torq/IREE Runtime
- Real-time 30 fps (33.3 ms) latency budget breakdown & NPU vs CPU live switching
- Full Grinn Sensor HAT & Board I/O:
    * RGB Status LEDs (red/green/blue:status) + Board NPU LED
    * Active Buzzer (MLT-9650 on BUZZERn GPIO)
    * Dual PDM Microphones (hw:0,0 stereo VU meter + clap trigger)
    * Physical User Button (/dev/input/event0)
- Live Web Debug Info Dashboard (port 8080, forward via adb forward tcp:8080 tcp:8080)
"""

from __future__ import annotations

import argparse
from collections import deque
import os
import signal
import sys
import threading
import time
from typing import Optional

import cv2
import numpy as np

from camera import OV5647Camera
from dashboard import DashboardServer
from hat_io import (
    ActiveBuzzerController,
    RGBLedController,
    UserButtonMonitor,
)
from inference import BUDGET_MS, MODEL_SPECS, InferenceResult, TorqVisionEngine
from llm_router import EdgeLLMRouter
from voice_pipeline import VoiceSentimentEngine

GESTURE_LED_MAP = {
    "rock": "red",
    "paper": "green",
    "scissor": "blue",
}
SENTIMENT_LED_MAP = {
    "positive": "green",
    "negative": "red",
    "neutral": "blue",
}
SENTIMENT_BUZZ_MAP = {
    "positive": "sentiment_pos",
    "negative": "sentiment_neg",
    "neutral": "sentiment_neu",
}


class CoralboardDemoApp:
    def __init__(self, models_dir: str, labels_path: str, port: int, unmute_buzzer: bool) -> None:
        self._stop = threading.Event()
        self._frame_lock = threading.Lock()
        self._latest_nv12: Optional[np.ndarray] = None
        self._latest_result: Optional[InferenceResult] = None
        self._camera_fps = 0.0
        self._loop_fps = 0.0
        self._last_gesture = "_unknown_"
        self._cand_gesture = "_unknown_"
        self._cand_streak = 0
        self._last_budget_over = False

        # Rolling 1-second time-series buckets (last 90s) for range chart telemetry
        self._ts_buckets: deque = deque(maxlen=90)
        self._ts_cur_sec: int = 0
        self._ts_cur_inf: list[float] = []
        self._ts_cur_tot: list[float] = []
        self._ts_cur_fps: float = 0.0
        self._ts_cur_backend: str = "npu"
        self._ts_cur_model: str = "gesture"

        print("[INIT] Loading Torq NPU & Cortex-A55 CPU compiled LiteRT models...", flush=True)
        self.engine = TorqVisionEngine(models_dir=models_dir, labels_path=labels_path)

        print("[INIT] Initializing Edge LLM (Gemma-3-270M-it-QAT Q4_0) + Sensor HAT peripherals...", flush=True)
        self.led = RGBLedController()
        self.buzzer = ActiveBuzzerController(muted=not unmute_buzzer)
        self.llm = EdgeLLMRouter(
            llama_dir="/home/root/coral_demo/llama",
            model_path=os.path.join(models_dir, "llm", "gemma-3-270m-it-qat-Q4_0.gguf"),
            port=8091,
        )
        self.voice = VoiceSentimentEngine(
            speech_dir=os.path.join(models_dir, "speech"),
            on_wake=self._on_voice_wake,
            on_epd_done=self._on_voice_epd_done,
            on_result=self._on_voice_result,
            on_idle=self._on_voice_idle,
            is_buzzer_active_fn=self.buzzer.is_recently_active,
            analyzer_fn=self.llm.analyze,
        )
        self.button = UserButtonMonitor(
            on_short_press=self._on_button_short,
            on_long_press=self._on_button_long,
        )

        # Boot RGB sweep (ends cleanly in OFF while waiting for hand/object)
        for c in ("green", "blue", "cyan", "off"):
            self.led.set_color(c, force=True)
            time.sleep(0.10)
        self.led.set_npu_indicator(self.engine.backend == "npu")

        print("[INIT] Starting OV5647 MIPI CSI-2 camera (640x480 NV12 @ 60fps)...", flush=True)
        self.camera = OV5647Camera(device="/dev/video0", width=640, height=480, fps=60)
        self.camera.start()

        assets_dir = "/home/root/coral_demo/assets"
        if not os.path.isdir(assets_dir):
            assets_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "assets"))

        print(f"[INIT] Starting Live Debug Info Dashboard on http://0.0.0.0:{port} ...", flush=True)
        self.dashboard = DashboardServer(
            host="0.0.0.0",
            port=port,
            get_status_fn=self.get_status,
            get_jpeg_fn=self.render_annotated_jpeg,
            control_fn=self.handle_control,
            assets_dir=assets_dir,
        )
        self.dashboard.start()

    def _on_voice_wake(self, label: str) -> None:
        # Hey Coral detected -> crisp wake buzzer beep + WHITE LED while recording until EPD
        self.led.set_color("white", force=True)
        self.buzzer.play("wake", force_unmuted=False)

    def _on_voice_epd_done(self, duration_s: float) -> None:
        # Speech ended (EPD) -> CYAN LED while SenseVoice-Small transcribes & analyzes sentiment
        self.led.set_color("cyan", force=True)

    def _on_voice_result(self, entry: dict) -> None:
        intent = entry.get("intent", "sentiment")
        if intent in ("calc", "count"):
            color = entry.get("led_color", "yellow")
            n = int(entry.get("beep_count", 0) or 0)
            self.led.set_color("off", force=True)

            def _pulse_led(on: bool) -> None:
                self.led.set_color(color if on else "off", force=True)

            self.buzzer.play_count(n, on_pulse=_pulse_led)
        else:
            sent = entry.get("sentiment", "neutral")
            color = SENTIMENT_LED_MAP.get(sent, "blue")
            buzz = SENTIMENT_BUZZ_MAP.get(sent, "sentiment_neu")
            self.led.set_color(color, force=True)
            self.buzzer.play(buzz, force_unmuted=False)

    def _on_voice_idle(self) -> None:
        # Voice hold finished -> hand LED control back to vision (OFF when idle)
        self.led.set_color("off", force=True)

    def _on_button_short(self) -> None:
        nxt_be = self.engine.toggle_backend()
        self.led.set_npu_indicator(nxt_be == "npu")
        self.led.flash("cyan" if nxt_be == "npu" else "yellow", duration=0.28)
        self.buzzer.play("npu" if nxt_be == "npu" else "cpu")
        print(f"[BUTTON] Short press -> switched backend to {nxt_be.upper()}", flush=True)

    def _on_button_long(self) -> None:
        muted = self.buzzer.toggle_mute()
        self.led.flash("yellow" if muted else "white", duration=0.35)
        if not muted:
            self.buzzer.play("toggle", force_unmuted=True)
        print(f"[BUTTON] Long press -> buzzer muted={muted}", flush=True)

    def _apply_hat_feedback(self, res: InferenceResult) -> None:
        self.led.set_npu_indicator(res.backend == "npu")
        # Voice pipeline owns the HAT RGB LED during Wake -> EPD Listening -> Transcribing -> 5s Result Hold
        if self.voice.is_owning_led():
            return
        if res.model_key == "gesture":
            cur = res.label if (res.detected and res.label in GESTURE_LED_MAP) else "_unknown_"
            if cur == self._cand_gesture:
                self._cand_streak += 1
            else:
                self._cand_gesture = cur
                self._cand_streak = 1

            # Require 6 consecutive frames (~90ms) before switching LED/buzzer to eliminate flicker
            if cur != "_unknown_" and self._cand_streak >= 6:
                self.led.set_color(GESTURE_LED_MAP[cur])
                if cur != self._last_gesture:
                    self.buzzer.play(cur)
                self._last_gesture = cur
            elif cur == "_unknown_" and self._cand_streak >= 4:
                # Idle / no hand detected: keep HAT RGB LED completely OFF
                self.led.set_color("off")
                self._last_gesture = "_unknown_"
            self._last_budget_over = False
        else:
            if not res.detected:
                # Unrecognized scene: keep HAT RGB LED OFF
                self.led.set_color("off")
                self._last_budget_over = False
            else:
                # Recognized object: Green = 33.3ms budget PASS, Red = budget EXCEEDED (+ single alert beep)
                self.led.set_color("green" if res.within_budget else "red")
                budget_over = not res.within_budget
                if budget_over and not self._last_budget_over:
                    self.buzzer.play("budget_over")
                self._last_budget_over = budget_over

    def render_annotated_jpeg(self) -> Optional[bytes]:
        with self._frame_lock:
            nv12 = self._latest_nv12
            res = self._latest_result
        if nv12 is None:
            return None

        bgr = self.camera.nv12_to_bgr(nv12)
        if res is not None:
            x1, y1, x2, y2 = res.roi_box
            # Google Blue (#1A73E8 -> BGR 232,115,26) when within 33.3ms budget, Google Red when exceeded
            box_color = (232, 115, 26) if res.within_budget else (37, 48, 217)
            cv2.rectangle(bgr, (x1, y1), (x2, y2), box_color, 2)

            # Minimal bottom-left pill caption directly on frame
            be_tag = "TORQ NPU" if res.backend == "npu" else "A55 CPU"
            caption = f"{res.display_label}  ·  {be_tag}  {res.inference_ms:.1f}ms"
            (tw, th), _ = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            overlay = bgr.copy()
            cv2.rectangle(overlay, (10, bgr.shape[0] - 36), (26 + tw, bgr.shape[0] - 10), (24, 28, 36), -1)
            cv2.addWeighted(overlay, 0.72, bgr, 0.28, 0, bgr)
            cv2.putText(
                bgr,
                caption,
                (18, bgr.shape[0] - 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        return enc.tobytes() if ok else None

    def _record_timeseries(self, res: InferenceResult, loop_fps: float) -> None:
        sec = int(time.time())
        if self._ts_cur_sec == 0:
            self._ts_cur_sec = sec
        if sec != self._ts_cur_sec and self._ts_cur_inf:
            self._ts_buckets.append(self._make_ts_bucket(self._ts_cur_sec))
            self._ts_cur_inf.clear()
            self._ts_cur_tot.clear()
            self._ts_cur_sec = sec
        elif sec != self._ts_cur_sec:
            self._ts_cur_sec = sec
        self._ts_cur_inf.append(res.inference_ms)
        self._ts_cur_tot.append(res.total_ms)
        self._ts_cur_fps = loop_fps
        self._ts_cur_backend = res.backend
        self._ts_cur_model = res.model_key

    def _make_ts_bucket(self, sec: int) -> dict:
        inf = self._ts_cur_inf
        tot = self._ts_cur_tot
        return {
            "t": sec,
            "inf_min": round(min(inf), 2),
            "inf_avg": round(sum(inf) / len(inf), 2),
            "inf_max": round(max(inf), 2),
            "tot_min": round(min(tot), 2),
            "tot_avg": round(sum(tot) / len(tot), 2),
            "tot_max": round(max(tot), 2),
            "fps": round(self._ts_cur_fps, 1),
            "backend": self._ts_cur_backend,
            "model": self._ts_cur_model,
            "n": len(inf),
        }

    def get_status(self) -> dict:
        with self._frame_lock:
            res = self._latest_result
            cam_fps = self._camera_fps
            loop_fps = self._loop_fps
            ts_series = list(self._ts_buckets)
            if self._ts_cur_inf:
                ts_series.append(self._make_ts_bucket(self._ts_cur_sec))

        model_key = self.engine.model_key
        backend = self.engine.backend
        if res is not None:
            pred = {
                "label": res.label,
                "display_label": res.display_label,
                "confidence": round(res.confidence, 4),
                "detected": res.detected,
                "skin_ratio": res.skin_ratio,
                "fg_ratio": res.fg_ratio,
                "valleys": res.valleys,
                "solidity": res.solidity,
                "top_k": res.top_k,
            }
            lat = {
                "capture_ms": round(res.capture_ms, 2),
                "preprocess_ms": round(res.preprocess_ms, 2),
                "inference_ms": round(res.inference_ms, 2),
                "postprocess_ms": round(res.postprocess_ms, 2),
                "total_ms": round(res.total_ms, 2),
                "budget_ms": BUDGET_MS,
                "within_budget": res.within_budget,
            }
        else:
            pred = {"label": "booting", "display_label": "Starting...", "confidence": 0.0, "top_k": []}
            lat = {
                "capture_ms": 0.0,
                "preprocess_ms": 0.0,
                "inference_ms": 0.0,
                "postprocess_ms": 0.0,
                "total_ms": 0.0,
                "budget_ms": BUDGET_MS,
                "within_budget": True,
            }

        return {
            "model": model_key,
            "model_spec": MODEL_SPECS[model_key],
            "backend": backend,
            "camera_fps": round(cam_fps, 1),
            "loop_fps": round(loop_fps, 1),
            "prediction": pred,
            "latency": lat,
            "timeseries": ts_series,
            "benchmarks": self.engine.get_benchmark_summary(),
            "hat": {
                "led": self.led.get_state(),
                "buzzer": self.buzzer.get_state(),
                "voice": self.voice.get_state(),
                "llm": self.llm.get_state(),
                "button": self.button.get_state(),
            },
        }

    def handle_control(self, payload: dict) -> dict:
        if "backend" in payload:
            prev_be = self.engine.backend
            be = self.engine.set_backend(str(payload["backend"]))
            self.led.set_npu_indicator(be == "npu")
            if be != prev_be:
                self.buzzer.play("npu" if be == "npu" else "cpu")
        if "model" in payload:
            self.engine.set_model(str(payload["model"]))
        if payload.get("recalibrate_bg"):
            self.engine.recalibrate_background()
            self.led.flash("cyan", duration=0.20)
            self.buzzer.play("toggle")
        if "led" in payload:
            color = str(payload["led"]).lower()
            if color == "auto":
                self.led.clear_manual_lock()
            else:
                hold = float(payload.get("hold_seconds", 15.0))
                self.led.set_manual_color(color, hold_seconds=hold)
        if payload.get("toggle_mute"):
            muted = self.buzzer.toggle_mute()
            if not muted:
                self.buzzer.play("toggle", force_unmuted=True)
        if "muted" in payload:
            self.buzzer.set_muted(bool(payload["muted"]))
        if payload.get("trigger_wake"):
            self.voice.trigger_wake("dashboard")
        if payload.get("test_utterance"):
            self.voice.simulate_text(str(payload["test_utterance"]))
        if payload.get("llm_prompt"):
            max_tok = int(payload.get("max_tokens", 48))
            self.llm.generate_stream_async(str(payload["llm_prompt"]), max_tokens=max_tok)
        if payload.get("beep_count") is not None:
            n = int(payload["beep_count"])
            self.buzzer.play_count(n, on_pulse=lambda on: self.led.set_color("yellow" if on else "off", force=True))
        if payload.get("beep"):
            self.buzzer.play(str(payload["beep"]), force_unmuted=True)
        return self.get_status()

    def run(self) -> None:
        print("[RUN] Real-time vision + HAT loop active. Press Ctrl+C to stop.", flush=True)
        last_seq = -1
        last_print = 0.0
        loop_times: list[float] = []

        while not self._stop.is_set():
            # Yield CPU cores briefly while SenseVoice or Gemma 3 270M streams tokens
            if self.voice.is_transcribing() or self.llm.is_generating():
                time.sleep(0.08)
                continue
            nv12, seq, cap_ms, cam_fps = self.camera.get_latest(wait_timeout=0.1)
            if nv12 is None or seq == last_seq:
                continue
            last_seq = seq

            res = self.engine.run_frame(nv12, self.camera.width, self.camera.height, cap_ms)
            self._apply_hat_feedback(res)

            now = time.perf_counter()
            loop_times.append(now)
            if len(loop_times) > 30:
                loop_times.pop(0)
            loop_fps = 0.0
            if len(loop_times) >= 2 and (loop_times[-1] - loop_times[0]) > 0:
                loop_fps = (len(loop_times) - 1) / (loop_times[-1] - loop_times[0])

            with self._frame_lock:
                self._latest_nv12 = nv12
                self._latest_result = res
                self._camera_fps = cam_fps
                self._loop_fps = loop_fps
                self._record_timeseries(res, loop_fps)

            if (now - last_print) >= 2.0:
                last_print = now
                led_s = self.led.get_state()
                v_s = self.voice.get_state()
                geo_s = f" V={res.valleys} S={res.solidity:.2f} skin={res.skin_ratio:.2f}" if res.detected else ""
                print(
                    f"[{res.model_key.upper()}/{res.backend.upper()}] "
                    f"pred={res.label} ({res.confidence*100:.0f}%{geo_s}) | "
                    f"total={res.total_ms:.2f}ms (cap={res.capture_ms:.1f} pre={res.preprocess_ms:.1f} "
                    f"inf={res.inference_ms:.2f} post={res.postprocess_ms:.2f}) | "
                    f"loop={loop_fps:.1f}fps cam={cam_fps:.1f}fps | "
                    f"LED={led_s['color']} VOICE={v_s['phase']} MIC_L={v_s['left_dbfs']:.1f}dB",
                    flush=True,
                )

    def shutdown(self) -> None:
        if self._stop.is_set():
            return
        self._stop.set()
        print("\n[STOP] Shutting down cleanly...", flush=True)
        self.dashboard.stop()
        self.camera.stop()
        self.voice.close()
        self.llm.close()
        self.button.close()
        self.buzzer.close()
        self.led.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Coralboard SL2619 LiteRT + Sensor HAT Demo")
    parser.add_argument("--models-dir", default="/home/root/coral_demo/models")
    parser.add_argument("--labels", default="/home/root/coral_demo/models/imagenet_labels.json")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--mute-buzzer", action="store_true", help="Start with buzzer muted (default: active)")
    args = parser.parse_args()

    app = CoralboardDemoApp(
        models_dir=args.models_dir,
        labels_path=args.labels,
        port=args.port,
        unmute_buzzer=not args.mute_buzzer,
    )

    def _sig_handler(_signum, _frame):
        app.shutdown()

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)

    try:
        app.run()
    finally:
        app.shutdown()


if __name__ == "__main__":
    main()
