#!/usr/bin/env python3
"""LiteRT -> TOSA MLIR -> Torq Compiler (.vmfb) Inference Engine for Coralboard SL2619.

Supports live runtime switching between:
- Backends: 'npu' (Synaptics Torq T1 / Coral NPU via 'torq') vs 'cpu' (Arm Cortex-A55 via 'local-task')
- Models:
  1. 'gesture': Rock/Paper/Scissors/Unknown INT8 LiteRT CNN (84x84 grayscale)
  2. 'mobilenet': MobileNetV2 224x224 INT8 ImageNet (1000 classes)
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import iree.runtime as rt
import numpy as np

BUDGET_MS = 33.33  # 30 fps real-time target (DevFest Incheon 2026 Slide 13)

GESTURE_CLASSES = ("rock", "paper", "scissor", "_unknown_")
GESTURE_DISPLAY = {
    "rock": "Rock",
    "paper": "Paper",
    "scissor": "Scissors",
    "_unknown_": "Waiting for hand",
}

MODEL_SPECS = {
    "gesture": {
        "name": "Gesture Detection (RPS INT8)",
        "source_tflite": "rock_paper_scissors_int8.tflite (80 KB, INT8)",
        "input_spec": "1x84x84x1 (Grayscale -> INT8)",
        "output_spec": "1x4 (rock, paper, scissor, _unknown_)",
        "npu_vmfb": "rps_int8_npu.vmfb",
        "cpu_vmfb": "rps_int8_cpu.vmfb",
    },
    "mobilenet": {
        "name": "MobileNetV2 224x224 INT8",
        "source_tflite": "MobileNetV2_int8.tflite (3.5 MB, INT8)",
        "input_spec": "1x224x224x3 (RGB INT8, zp=-128)",
        "output_spec": "1x1000 (ImageNet INT8)",
        "npu_vmfb": "mbv2_v151_npu.vmfb",
        "cpu_vmfb": "mbv2_v151_cpu.vmfb",
    },
}


@dataclass
class InferenceResult:
    model_key: str
    backend: str
    label: str
    display_label: str
    confidence: float
    top_k: List[Tuple[str, float]]
    capture_ms: float
    preprocess_ms: float
    inference_ms: float
    postprocess_ms: float
    total_ms: float
    within_budget: bool
    roi_box: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    detected: bool = False
    skin_ratio: float = 0.0
    fg_ratio: float = 0.0
    valleys: int = 0
    solidity: float = 0.0


class _LoadedModule:
    def __init__(self, device_uri: str, vmfb_path: str) -> None:
        self.device_uri = device_uri
        self.vmfb_path = vmfb_path
        self.cfg = rt.Config(device_uri)
        self.vm_module = rt.VmModule.mmap(self.cfg.vm_instance, vmfb_path)
        self._invocations = 0
        self._reset_context()

    def _reset_context(self) -> None:
        self.ctx = rt.SystemContext(config=self.cfg)
        self.ctx.add_vm_module(self.vm_module)
        self.fn = self.ctx.modules.module["main"]

    def invoke(self, tensor: np.ndarray) -> np.ndarray:
        self._invocations += 1
        # Workaround for torq-runtime v1.5.1 per-context linear latency creep (~1.6us/call)
        if self.device_uri == "torq" and (self._invocations % 300) == 0:
            self._reset_context()
        return self.fn(tensor).to_host()


class TorqVisionEngine:
    """Manages compiled NPU and CPU VMFB models and tracks rolling latency stats."""

    def __init__(self, models_dir: str, labels_path: str) -> None:
        self.models_dir = models_dir
        self._lock = threading.Lock()
        self._modules: Dict[Tuple[str, str], _LoadedModule] = {}
        self._model_key = "gesture"
        self._backend = "npu"

        self._imagenet_labels: List[str] = []
        if os.path.exists(labels_path):
            with open(labels_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                self._imagenet_labels = data.get("labels", [])

        # Rolling inference latency buffers per (model, backend) for live NPU vs CPU comparison
        self._infer_hist: Dict[Tuple[str, str], deque] = {
            (m, b): deque(maxlen=30)
            for m in ("gesture", "mobilenet")
            for b in ("npu", "cpu")
        }
        self._total_hist: Dict[Tuple[str, str], deque] = {
            (m, b): deque(maxlen=30)
            for m in ("gesture", "mobilenet")
            for b in ("npu", "cpu")
        }

        # Temporal smoothing for gesture stability (10-frame probability average, ~150ms)
        self._gesture_prob_window: deque = deque(maxlen=10)
        # Adaptive background model for no-hand rejection (eliminates false triggers on static room/ceiling)
        self._bg_gray: Optional[np.ndarray] = None
        self._bg_warmup_frames = 0

        self._preload_all()

    def recalibrate_background(self) -> None:
        with self._lock:
            self._bg_gray = None
            self._bg_warmup_frames = 0
            self._gesture_prob_window.clear()

    def _preload_all(self) -> None:
        device_map = {"npu": "torq", "cpu": "local-task"}
        dummy_inputs = {
            "gesture": np.zeros((1, 84, 84, 1), dtype=np.float32),
            "mobilenet": np.zeros((1, 224, 224, 3), dtype=np.int8),
        }
        for model_key, spec in MODEL_SPECS.items():
            for backend in ("npu", "cpu"):
                vmfb_path = os.path.join(self.models_dir, spec[f"{backend}_vmfb"])
                if not os.path.exists(vmfb_path):
                    continue
                mod = _LoadedModule(device_map[backend], vmfb_path)
                # Warmup + initial baseline measurement so comparison panel is populated on boot
                x = dummy_inputs[model_key]
                mod.invoke(x)
                for _ in range(3):
                    t0 = time.perf_counter()
                    mod.invoke(x)
                    dt = (time.perf_counter() - t0) * 1000.0
                    self._infer_hist[(model_key, backend)].append(dt)
                self._modules[(model_key, backend)] = mod

    @property
    def model_key(self) -> str:
        with self._lock:
            return self._model_key

    @property
    def backend(self) -> str:
        with self._lock:
            return self._backend

    def set_backend(self, backend: str) -> str:
        if backend not in ("npu", "cpu"):
            return self.backend
        with self._lock:
            if (self._model_key, backend) in self._modules:
                self._backend = backend
            return self._backend

    def toggle_backend(self) -> str:
        with self._lock:
            nxt = "cpu" if self._backend == "npu" else "npu"
            if (self._model_key, nxt) in self._modules:
                self._backend = nxt
            return self._backend

    def set_model(self, model_key: str) -> str:
        if model_key not in MODEL_SPECS:
            return self.model_key
        with self._lock:
            if (model_key, self._backend) in self._modules:
                self._model_key = model_key
                self._gesture_prob_window.clear()
            return self._model_key

    def toggle_model(self) -> str:
        with self._lock:
            nxt = "mobilenet" if self._model_key == "gesture" else "gesture"
            if (nxt, self._backend) in self._modules:
                self._model_key = nxt
                self._gesture_prob_window.clear()
            return self._model_key

    def _analyze_hand_geometry(
        self, gray_roi: np.ndarray, bg_gray: Optional[np.ndarray], skin_mask_120: np.ndarray, skin_ratio: float
    ) -> Tuple[np.ndarray, int, float]:
        """Fast (<0.8 ms) 120x120 overhead hand silhouette geometry for Rock/Paper/Scissors.

        Uses clean native 120x120 YCbCr skin mask when bare hand is visible (avoiding
        ceiling/arm shadow bridging between fingers that breaks both Scissors and Paper!).
        """
        g_size = 120
        if skin_ratio >= 0.035:
            # Pure 120x120 skin mask: crisp finger separation, zero shadow bridging!
            mask = (skin_mask_120.astype(np.uint8)) * 255
        elif bg_gray is not None:
            gray_120 = cv2.resize(gray_roi, (g_size, g_size), interpolation=cv2.INTER_AREA).astype(np.float32)
            bg_120 = cv2.resize(bg_gray, (g_size, g_size), interpolation=cv2.INTER_LINEAR)
            mask = (np.abs(gray_120 - bg_120) > 18.0).astype(np.uint8) * 255
        else:
            return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), 0, 0.0

        # Light 3x3 open only (cleans stray pixel specks without closing inter-finger gaps)
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), 0, 0.0

        cnt = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(cnt))
        if area < 420.0:  # < ~3% of 120x120 ROI
            return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), 0, 0.0

        hull_pts = cv2.convexHull(cnt)
        hull_area = float(cv2.contourArea(hull_pts))
        solidity = area / max(hull_area, 1.0)
        _, _, bw, bh = cv2.boundingRect(cnt)
        max_dim = float(max(bw, bh, 1))
        min_dim = float(max(min(bw, bh), 1))
        aspect = max_dim / min_dim
        bbox_fill = area / max(float(bw * bh), 1.0)

        # Fine contour approximation preserves sharp V-valleys between fingers
        eps = 0.007 * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, eps, True)
        hull_idx = cv2.convexHull(approx, returnPoints=False)

        valleys = 0
        max_depth_ratio = 0.0
        if hull_idx is not None and len(hull_idx) >= 3 and len(approx) >= 4:
            try:
                defects = cv2.convexityDefects(approx, hull_idx)
            except cv2.error:
                defects = None
            if defects is not None:
                min_depth = max(3.2, 0.09 * max_dim)
                for i in range(defects.shape[0]):
                    s, e, f, d = defects[i, 0]
                    depth = d / 256.0
                    if depth < min_depth:
                        continue
                    start = approx[s][0].astype(np.float32)
                    end = approx[e][0].astype(np.float32)
                    far = approx[f][0].astype(np.float32)
                    v1 = start - far
                    v2 = end - far
                    n1 = float(np.linalg.norm(v1))
                    n2 = float(np.linalg.norm(v2))
                    if n1 < 1e-3 or n2 < 1e-3:
                        continue
                    cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
                    angle_deg = float(np.degrees(np.arccos(cos_a)))
                    # True inter-finger V-valleys have acute/right angles (< 98 deg)
                    if angle_deg < 98.0:
                        valleys += 1
                        max_depth_ratio = max(max_depth_ratio, depth / max_dim)

        # Clean geometric mapping [rock, paper, scissor, _unknown_]
        # 1) PAPER (5 spread fingers): 3+ valleys, OR 2 valleys with wide open palm fan (low aspect & low fill)
        if valleys >= 3 or (valleys == 2 and solidity < 0.72 and aspect < 1.32 and bbox_fill < 0.54):
            probs = np.array([0.04, 0.90, 0.06, 0.0], dtype=np.float32)
        # 2) SCISSORS (2 extended V-fingers): 1 or 2 clear valleys (narrower/elongated vs wide 5-finger fan)
        elif valleys in (1, 2):
            if valleys == 1 and max_depth_ratio < 0.12 and solidity > 0.87:
                # Tiny shallow wrist crease on a compact fist -> ROCK
                probs = np.array([0.80, 0.04, 0.16, 0.0], dtype=np.float32)
            else:
                probs = np.array([0.05, 0.07, 0.88, 0.0], dtype=np.float32)
        # 3) 0 valleys: compact fist = ROCK, elongated 2-finger silhouette = SCISSORS
        else:
            if solidity >= 0.79:
                probs = np.array([0.90, 0.04, 0.06, 0.0], dtype=np.float32)
            elif aspect >= 1.36:
                probs = np.array([0.14, 0.12, 0.74, 0.0], dtype=np.float32)
            else:
                probs = np.array([0.24, 0.60, 0.16, 0.0], dtype=np.float32)

        return probs, valleys, round(solidity, 3)

    def run_frame(self, nv12: np.ndarray, width: int, height: int, capture_ms: float) -> InferenceResult:
        with self._lock:
            model_key = self._model_key
            backend = self._backend
            mod = self._modules[(model_key, backend)]

        # Center square ROI (480x480 inside 640x480)
        side = min(width, height)
        x1 = (width - side) // 2
        y1 = (height - side) // 2
        x2 = x1 + side
        y2 = y1 + side

        # --- Stage 2: Preprocess + Fast Native NV12 Presence Gate (<0.2 ms) ---
        t_pre0 = time.perf_counter()
        # Native NV12 Y & UV planes at crisp 120x120 resolution for shadow-free indoor skin mask (<0.3 ms!)
        y_sub = nv12[y1:y2:4, x1:x2:4]
        y_sub_f = y_sub.astype(np.float32)
        uv_plane = nv12[height:, :].reshape(height // 2, width // 2, 2)
        uv_sub = uv_plane[y1 // 2 : y2 // 2 : 2, x1 // 2 : x2 // 2 : 2]
        cb_sub = uv_sub[:, :, 0]
        cr_sub = uv_sub[:, :, 1]
        skin_mask = (y_sub >= 35) & (cr_sub >= 133) & (cr_sub <= 176) & (cb_sub >= 77) & (cb_sub <= 126)

        # Adaptive 84x84 grayscale background diff for foreground motion/object presence
        gray_roi = nv12[y1:y2, x1:x2]
        small_gray = cv2.resize(gray_roi, (84, 84), interpolation=cv2.INTER_AREA).astype(np.float32)
        if self._bg_gray is None or self._bg_warmup_frames < 25:
            if self._bg_gray is None:
                self._bg_gray = small_gray.copy()
            else:
                self._bg_gray = 0.75 * self._bg_gray + 0.25 * small_gray
            self._bg_warmup_frames += 1
            fg_ratio = 0.0
            fg_skin_ratio = 0.0
            fg_skin_mask = np.zeros_like(skin_mask, dtype=bool)
        else:
            bg_120 = cv2.resize(self._bg_gray, (120, 120), interpolation=cv2.INTER_LINEAR)
            # Illumination-invariant diff: removes global AE / brightness step changes!
            y_zero = y_sub_f - float(y_sub_f.mean())
            bg_zero = bg_120 - float(bg_120.mean())
            fg_mask_120 = np.abs(y_zero - bg_zero) > 20.0
            fg_ratio = float(fg_mask_120.mean())
            fg_skin_mask = skin_mask & fg_mask_120
            fg_skin_ratio = float(fg_skin_mask.mean())

        skin_ratio = fg_skin_ratio
        # Global scene change (>72% of frame) or lighting jump is NOT a hand -> quickly re-anchor background
        if fg_ratio > 0.72 and self._bg_gray is not None:
            self._bg_gray = 0.5 * self._bg_gray + 0.5 * small_gray
            hand_present = False
        else:
            # Require BOTH localized foreground (6%..72%) AND skin color (eliminates static wood ceilings & AE shifts)
            hand_present = (fg_skin_ratio >= 0.055) and (0.06 <= fg_ratio <= 0.72)
            if not hand_present and self._bg_gray is not None:
                alpha = 0.06 if fg_skin_ratio < 0.02 else 0.015
                self._bg_gray = (1.0 - alpha) * self._bg_gray + alpha * small_gray

        if model_key == "gesture":
            # Samplewise mean & std normalization matching SiliconLabs MLTK training pipeline
            mean = float(small_gray.mean())
            std = float(small_gray.std())
            norm = (small_gray - mean) / (std + 1e-6)
            inp = np.ascontiguousarray(norm.reshape(1, 84, 84, 1), dtype=np.float32)
        else:
            # MobileNetV2 224x224 INT8: NV12 -> RGB -> center crop -> resize -> XOR 0x80 (exact uint8 - 128)
            rgb = cv2.cvtColor(nv12, cv2.COLOR_YUV2RGB_NV12)
            roi_rgb = rgb[y1:y2, x1:x2]
            small = cv2.resize(roi_rgb, (224, 224), interpolation=cv2.INTER_LINEAR)
            q = np.bitwise_xor(small, np.uint8(0x80)).view(np.int8)
            inp = np.ascontiguousarray(q.reshape(1, 224, 224, 3))
        t_pre1 = time.perf_counter()
        pre_ms = (t_pre1 - t_pre0) * 1000.0

        # --- Stage 3: LiteRT / Torq Inference ---
        t_inf0 = time.perf_counter()
        out = mod.invoke(inp)
        t_inf1 = time.perf_counter()
        inf_ms = (t_inf1 - t_inf0) * 1000.0

        # --- Stage 4: Postprocess ---
        t_post0 = time.perf_counter()
        detected = False
        valleys = 0
        solidity = 0.0
        if model_key == "gesture":
            cnn_probs = np.squeeze(out).astype(np.float32)
            if not hand_present:
                self._gesture_prob_window.clear()
                label = "_unknown_"
                conf = 0.0
                display_label = "Waiting for hand"
                top_k = [
                    ("_unknown_", 1.0),
                    ("rock", 0.0),
                    ("paper", 0.0),
                    ("scissor", 0.0),
                ]
            else:
                geo_probs, valleys, solidity = self._analyze_hand_geometry(
                    gray_roi, self._bg_gray, fg_skin_mask, fg_skin_ratio
                )
                # Fuse Torq NPU LiteRT CNN output (20%) + shadow-free 120x120 skin silhouette geometry (80%)
                if geo_probs[3] > 0.5:
                    fused = cnn_probs
                else:
                    fused = 0.20 * cnn_probs + 0.80 * geo_probs
                    s = float(fused.sum())
                    if s > 1e-6:
                        fused = fused / s

                self._gesture_prob_window.append(fused)
                avg_probs = np.mean(np.stack(self._gesture_prob_window, axis=0), axis=0)
                top_idx = int(np.argmax(avg_probs))
                top_conf = float(avg_probs[top_idx])
                if GESTURE_CLASSES[top_idx] != "_unknown_" and top_conf >= 0.62:
                    label = GESTURE_CLASSES[top_idx]
                    conf = top_conf
                    detected = True
                else:
                    label = "_unknown_"
                    conf = float(avg_probs[3])
                display_label = GESTURE_DISPLAY[label]
                top_k = [
                    (GESTURE_CLASSES[i], round(float(avg_probs[i]), 4))
                    for i in np.argsort(avg_probs)[::-1]
                ]
        else:
            scores = (np.squeeze(out).astype(np.float32) + 128.0) / 256.0
            top_indices = np.argsort(scores)[::-1][:5]
            top_k = []
            for idx in top_indices:
                idx_int = int(idx)
                name = (
                    self._imagenet_labels[idx_int]
                    if idx_int < len(self._imagenet_labels)
                    else f"class_{idx_int}"
                )
                short_name = name.split(",")[0].strip()
                top_k.append((short_name, round(float(scores[idx_int]), 4)))
            top_name, top_conf = top_k[0]
            if top_conf >= 0.20:
                label = top_name
                conf = top_conf
                detected = True
                display_label = f"{label} ({conf * 100:.1f}%)"
            else:
                label = "_unknown_"
                conf = top_conf
                detected = False
                display_label = "Waiting"
        t_post1 = time.perf_counter()
        post_ms = (t_post1 - t_post0) * 1000.0

        total_ms = capture_ms + pre_ms + inf_ms + post_ms
        with self._lock:
            self._infer_hist[(model_key, backend)].append(inf_ms)
            self._total_hist[(model_key, backend)].append(total_ms)

        return InferenceResult(
            model_key=model_key,
            backend=backend,
            label=label,
            display_label=display_label,
            confidence=conf,
            top_k=top_k,
            capture_ms=capture_ms,
            preprocess_ms=pre_ms,
            inference_ms=inf_ms,
            postprocess_ms=post_ms,
            total_ms=total_ms,
            within_budget=total_ms <= BUDGET_MS,
            roi_box=(x1, y1, x2, y2),
            detected=detected,
            skin_ratio=round(skin_ratio, 4),
            fg_ratio=round(fg_ratio, 4),
            valleys=valleys,
            solidity=solidity,
        )

    def get_benchmark_summary(self) -> dict:
        with self._lock:
            out = {}
            for m in ("gesture", "mobilenet"):
                npu_vals = list(self._infer_hist[(m, "npu")])
                cpu_vals = list(self._infer_hist[(m, "cpu")])
                npu_ms = float(np.mean(npu_vals)) if npu_vals else 0.0
                cpu_ms = float(np.mean(cpu_vals)) if cpu_vals else 0.0
                speedup = (cpu_ms / npu_ms) if (npu_ms > 0 and cpu_ms > 0) else 0.0
                out[m] = {
                    "spec": MODEL_SPECS[m],
                    "npu_infer_ms": round(npu_ms, 2),
                    "cpu_infer_ms": round(cpu_ms, 2),
                    "speedup": round(speedup, 1),
                    "npu_total_ms": round(float(np.mean(self._total_hist[(m, "npu")])), 2)
                    if self._total_hist[(m, "npu")]
                    else round(npu_ms, 2),
                    "cpu_total_ms": round(float(np.mean(self._total_hist[(m, "cpu")])), 2)
                    if self._total_hist[(m, "cpu")]
                    else round(cpu_ms, 2),
                }
            return out
