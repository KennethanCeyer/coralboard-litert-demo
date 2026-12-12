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
    landmarks: Optional[dict] = None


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

        # Temporal smoothing for gesture stability (5-frame probability average, ~150ms)
        self._gesture_prob_window: deque = deque(maxlen=5)
        # 3-channel (Y, Cb, Cr) 120x120 background model + dead-still auto re-anchor
        self._bg_y: Optional[np.ndarray] = None
        self._bg_cb: Optional[np.ndarray] = None
        self._bg_cr: Optional[np.ndarray] = None
        self._prev_y: Optional[np.ndarray] = None
        self._bg_warmup_frames = 0
        self._static_bg_frames = 0

        self._preload_all()

    def recalibrate_background(self) -> None:
        with self._lock:
            self._bg_y = None
            self._bg_cb = None
            self._bg_cr = None
            self._prev_y = None
            self._bg_warmup_frames = 0
            self._static_bg_frames = 0
            self._gesture_prob_window.clear()

    def soft_reanchor_background(self) -> None:
        """Briefly re-blend background after camera AE changes so exposure shifts never false-trigger."""
        with self._lock:
            self._bg_warmup_frames = 34
            self._static_bg_frames = 0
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
        self,
        fg_mask_120: np.ndarray,
        roi_box: Tuple[int, int, int, int],
        frame_w: int,
        frame_h: int,
    ) -> Tuple[np.ndarray, int, float, Optional[dict]]:
        """Fast (<1.0 ms) inscribed-palm distance-transform + radial-peak fingertip landmark detector.

        1. Uses 3-channel background-subtracted hand silhouette (immune to wooden ceilings & backlighting).
        2. Finds exact palm center (cx, cy) & inscribed radius R via cv2.distanceTransform.
        3. Detects true extended fingertips as radial distance peaks (>1.56*R) along the contour,
           excluding ROI border pixels where the wrist enters.
        4. Maps extended finger count (0 -> Rock, 1-2 -> Scissors, 3-5 -> Paper) with crisp landmarks.
        """
        g_size = 120
        mask = (fg_mask_120.astype(np.uint8)) * 255

        # Keep morphological kernels small (3x3) so narrow inter-finger gaps NEVER merge into a mitten!
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k3)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k3)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), 0, 0.0, None

        cnt = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(cnt))
        if area < 520.0 or area > (g_size * g_size * 0.72):
            return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), 0, 0.0, None

        # Fill interior holes cleanly so distanceTransform finds the true solid palm center
        filled = np.zeros((g_size, g_size), dtype=np.uint8)
        cv2.drawContours(filled, [cnt], -1, 255, thickness=cv2.FILLED)
        contours2, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours2:
            return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), 0, 0.0, None
        cnt = max(contours2, key=cv2.contourArea)
        area = float(cv2.contourArea(cnt))

        # Fast inscribed palm circle via 3x3 Euclidean distance transform (~0.2 ms)
        dist_map = cv2.distanceTransform(filled, cv2.DIST_L2, 3)
        _, max_r, _, max_loc = cv2.minMaxLoc(dist_map)
        palm_r = float(max_r)
        if palm_r < 8.0:
            return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), 0, 0.0, None
        cx_g, cy_g = float(max_loc[0]), float(max_loc[1])

        hull_pts = cv2.convexHull(cnt)
        hull_area = float(cv2.contourArea(hull_pts))
        solidity = area / max(hull_area, 1.0)

        # Extract radial distance profile along the contour around the true palm center
        pts = cnt[:, 0, :].astype(np.float32)  # shape (N, 2)
        n_pts = len(pts)
        if n_pts < 20:
            return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), 0, 0.0, None

        dx = pts[:, 0] - cx_g
        dy = pts[:, 1] - cy_g
        radii = np.hypot(dx, dy)
        angles = np.arctan2(dy, dx)

        # Circular moving-average smoothing (window=5) + vectorized local-max peak finder (<0.1 ms in NumPy/OpenCV!)
        pad = 2
        r_pad = np.concatenate([radii[-pad:], radii, radii[:pad]])
        r_smooth = np.convolve(r_pad, np.ones(5, dtype=np.float32) / 5.0, mode="valid")

        # Identify ONLY the single wrist entry edge (do NOT discard fingertips touching the top edge!)
        border_margin = 3.0
        edge_masks = {
            "bottom": pts[:, 1] >= (g_size - 1 - border_margin),
            "top": pts[:, 1] <= border_margin,
            "left": pts[:, 0] <= border_margin,
            "right": pts[:, 0] >= (g_size - 1 - border_margin),
        }
        # Pick the edge with the largest contiguous wrist contact (default bias toward bottom if tied)
        wrist_edge = max(
            edge_masks.keys(),
            key=lambda k: int(edge_masks[k].sum()) + (6 if k == "bottom" and edge_masks[k].sum() >= 6 else 0),
        )
        on_wrist = edge_masks[wrist_edge] if int(edge_masks[wrist_edge].sum()) >= 5 else np.zeros(n_pts, dtype=bool)
        wrist_angle: Optional[float] = None
        if np.any(on_wrist):
            wx = float(np.mean(dx[on_wrist]))
            wy = float(np.mean(dy[on_wrist]))
            if wx * wx + wy * wy > 16.0:
                wrist_angle = float(np.arctan2(wy, wx))

        def _ang_diff(a: float, b: float) -> float:
            d = (a - b + np.pi) % (2.0 * np.pi) - np.pi
            return abs(float(d))

        # Vectorized circular dilation finds true extended fingertips (>= 1.38 * palm_r; handles close-up hands too!)
        tip_thresh = max(palm_r * 1.38, palm_r + 7.5)
        win = max(5, min(14, n_pts // 28))
        r_wrap = np.concatenate([r_smooth[-win:], r_smooth, r_smooth[:win]]).reshape(1, -1)
        r_dil = cv2.dilate(r_wrap, np.ones((1, 2 * win + 1), dtype=np.uint8))[0, win : win + n_pts]
        peak_mask = (~on_wrist) & (r_smooth >= tip_thresh) & (r_smooth >= (r_dil - 1e-4))
        peak_indices = np.flatnonzero(peak_mask)

        cand_tips: List[Tuple[float, float, float, float, int]] = []
        for idx_i in peak_indices:
            i = int(idx_i)
            ang_i = float(angles[i])
            if wrist_angle is not None and _ang_diff(ang_i, wrist_angle) < 0.65:
                continue
            cand_tips.append((float(r_smooth[i]), float(pts[i, 0]), float(pts[i, 1]), ang_i, i))

        # Sort strongest peaks first and deduplicate by angle (>= 14 deg) & distance (>= 0.45 * palm_r)
        cand_tips.sort(key=lambda t: t[0], reverse=True)
        tips_g: List[Tuple[float, float, float, int]] = []
        min_sep2 = (0.45 * palm_r) ** 2
        for r_val, tx, ty, tang, tidx in cand_tips:
            if all((tx - ux) ** 2 + (ty - uy) ** 2 >= min_sep2 and _ang_diff(tang, uang) >= 0.24 for ux, uy, uang, _ in tips_g):
                tips_g.append((tx, ty, tang, tidx))
            if len(tips_g) >= 5:
                break

        # Order fingertips along contour order to locate exact inter-finger valleys between consecutive tips
        tips_g.sort(key=lambda t: t[3])
        valley_pts_g: List[Tuple[float, float]] = []
        if len(tips_g) >= 2:
            for k in range(len(tips_g)):
                i1 = tips_g[k][3]
                i2 = tips_g[(k + 1) % len(tips_g)]
                i2 = i2[3]
                span = (i2 - i1) % n_pts
                if span < 4 or span > int(n_pts * 0.55):
                    continue
                idxs = (i1 + np.arange(2, span - 1)) % n_pts
                valid = idxs[~on_wrist[idxs]]
                if valid.size == 0:
                    continue
                best_idx = int(valid[int(np.argmin(r_smooth[valid]))])
                if float(r_smooth[best_idx]) < palm_r * 1.48:
                    valley_pts_g.append((float(pts[best_idx, 0]), float(pts[best_idx, 1])))

        n_fingers = len(tips_g)
        valleys = len(valley_pts_g)

        # Map 120x120 ROI coords -> normalized [0..1] full-frame coords
        x1, y1, x2, y2 = roi_box
        roi_w = float(x2 - x1)
        roi_h = float(y2 - y1)

        def _norm_pt(px: float, py: float) -> List[float]:
            fx = (x1 + (px / g_size) * roi_w) / float(frame_w)
            fy = (y1 + (py / g_size) * roi_h) / float(frame_h)
            return [round(fx, 4), round(fy, 4)]

        outline = cv2.approxPolyDP(cnt, 0.015 * cv2.arcLength(cnt, True), True)
        contour_norm = [_norm_pt(float(p[0][0]), float(p[0][1])) for p in outline[:36]]

        landmarks = {
            "palm": _norm_pt(cx_g, cy_g),
            "palm_r": round((palm_r / g_size) * (roi_w / float(frame_w)), 4),
            "fingers": n_fingers,
            "tips": [_norm_pt(tx, ty) for tx, ty, _, _ in tips_g],
            "valleys": [_norm_pt(vx, vy) for vx, vy in valley_pts_g[:4]],
            "contour": contour_norm,
        }

        # Clean, physically grounded Rock / Paper / Scissors mapping from extended finger count
        if n_fingers == 0:
            probs = np.array([0.94, 0.03, 0.03, 0.0], dtype=np.float32)
        elif n_fingers == 1:
            if solidity >= 0.78:
                probs = np.array([0.82, 0.06, 0.12, 0.0], dtype=np.float32)
            else:
                probs = np.array([0.15, 0.10, 0.75, 0.0], dtype=np.float32)
        elif n_fingers == 2:
            probs = np.array([0.04, 0.06, 0.90, 0.0], dtype=np.float32)
        else:
            probs = np.array([0.03, 0.92, 0.05, 0.0], dtype=np.float32)

        return probs, valleys, round(solidity, 3), landmarks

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
        # Native NV12 Y, Cb, Cr planes at crisp 120x120 resolution
        y_sub = nv12[y1:y2:4, x1:x2:4]
        y_sub_f = y_sub.astype(np.float32)
        uv_plane = nv12[height:, :].reshape(height // 2, width // 2, 2)
        uv_sub = uv_plane[y1 // 2 : y2 // 2 : 2, x1 // 2 : x2 // 2 : 2]
        cb_sub = uv_sub[:, :, 0]
        cr_sub = uv_sub[:, :, 1]
        cb_f = cb_sub.astype(np.float32)
        cr_f = cr_sub.astype(np.float32)
        skin_mask = (y_sub >= 28) & (y_sub <= 235) & (cr_sub >= 130) & (cr_sub <= 178) & (cb_sub >= 74) & (cb_sub <= 128)

        # 84x84 grayscale for Torq NPU RPS CNN
        gray_roi = nv12[y1:y2, x1:x2]
        small_gray = cv2.resize(gray_roi, (84, 84), interpolation=cv2.INTER_AREA).astype(np.float32)
        frame_motion = float(np.abs(y_sub_f - self._prev_y).mean()) if self._prev_y is not None else 0.0
        self._prev_y = y_sub_f.copy()

        # 3-channel (Y, Cb, Cr) background model: warmup 40 frames (~1.2s) so initial AE settles first!
        if self._bg_y is None or self._bg_warmup_frames < 40:
            if self._bg_y is None:
                self._bg_y = y_sub_f.copy()
                self._bg_cb = cb_f.copy()
                self._bg_cr = cr_f.copy()
            else:
                self._bg_y = 0.70 * self._bg_y + 0.30 * y_sub_f
                self._bg_cb = 0.70 * self._bg_cb + 0.30 * cb_f
                self._bg_cr = 0.70 * self._bg_cr + 0.30 * cr_f
            self._bg_warmup_frames += 1
            fg_ratio = 0.0
            fg_skin_ratio = 0.0
            fg_mask_120 = np.zeros_like(skin_mask, dtype=bool)
        else:
            dy_bg = np.abs(y_sub_f - self._bg_y)
            dcb_bg = np.abs(cb_f - self._bg_cb)
            dcr_bg = np.abs(cr_f - self._bg_cr)
            # Exclude clipped white ceiling lamps (y >= 225) and deep black objects (y <= 28)
            valid_luma = (y_sub > 28) & (y_sub < 225)
            raw_fg = ((dy_bg > 20.0) | (dcb_bg > 8.5) | (dcr_bg > 8.5)) & valid_luma
            # Small 3x3 bridge preserves narrow finger gaps without merging fingers into a mitten
            fg_dil = cv2.dilate(raw_fg.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            fg_mask_120 = raw_fg | (skin_mask & fg_dil)
            fg_ratio = float(fg_mask_120.mean())
            fg_skin_ratio = float((skin_mask & fg_mask_120).mean())

        skin_ratio = fg_skin_ratio

        # Auto-reanchor background when AE shifts globally (>65% of frame) OR scene is static for ~1.5s
        # (OV5647 sensor noise on an empty ceiling is ~2.0-3.5, so threshold < 4.5 reliably detects static room)
        if fg_ratio > 0.65 and self._bg_y is not None:
            self._bg_y = 0.40 * self._bg_y + 0.60 * y_sub_f
            self._bg_cb = 0.40 * self._bg_cb + 0.60 * cb_f
            self._bg_cr = 0.40 * self._bg_cr + 0.60 * cr_f
            self._static_bg_frames = 0
            hand_present = False
        elif fg_ratio > 0.06 and frame_motion < 4.5:
            self._static_bg_frames += 1
            if self._static_bg_frames >= 50 and self._bg_y is not None:
                self._bg_y = y_sub_f.copy()
                self._bg_cb = cb_f.copy()
                self._bg_cr = cr_f.copy()
                self._static_bg_frames = 0
                fg_ratio = 0.0
                fg_skin_ratio = 0.0
                skin_ratio = 0.0
                hand_present = False
            else:
                hand_present = 0.05 <= fg_ratio <= 0.65
        else:
            self._static_bg_frames = 0
            hand_present = 0.05 <= fg_ratio <= 0.65
            if not hand_present and fg_ratio < 0.05 and self._bg_y is not None:
                self._bg_y = 0.99 * self._bg_y + 0.01 * y_sub_f
                self._bg_cb = 0.99 * self._bg_cb + 0.01 * cb_f
                self._bg_cr = 0.99 * self._bg_cr + 0.01 * cr_f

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
        landmarks: Optional[dict] = None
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
                geo_probs, valleys, solidity, landmarks = self._analyze_hand_geometry(
                    fg_mask_120, (x1, y1, x2, y2), width, height
                )
                if landmarks is None or geo_probs[3] > 0.5:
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
                    # Fuse Torq NPU LiteRT CNN (35%) + inscribed-palm radial finger count (65%)
                    fused = 0.35 * cnn_probs + 0.65 * geo_probs
                    s = float(fused.sum())
                    if s > 1e-6:
                        fused = fused / s

                    self._gesture_prob_window.append(fused)
                    avg_probs = np.mean(np.stack(self._gesture_prob_window, axis=0), axis=0)
                    top_idx = int(np.argmax(avg_probs))
                    top_conf = float(avg_probs[top_idx])
                    if GESTURE_CLASSES[top_idx] != "_unknown_" and top_conf >= 0.55:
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
            if top_conf >= 0.08:
                label = top_name
                conf = top_conf
                detected = True
                display_label = f"{label}"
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
            landmarks=landmarks,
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
