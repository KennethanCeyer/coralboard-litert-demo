#!/usr/bin/env python3
"""Run 4-mode live benchmark against Coralboard demo REST API and save snapshot."""
import json
import time
import urllib.request

BASE = "http://127.0.0.1:8090"

def post(d):
    req = urllib.request.Request(
        f"{BASE}/api/control",
        data=json.dumps(d).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.loads(r.read())

def get():
    with urllib.request.urlopen(f"{BASE}/api/status", timeout=5) as r:
        return json.loads(r.read())

for model, backend in [("gesture", "npu"), ("gesture", "cpu"), ("mobilenet", "npu"), ("mobilenet", "cpu")]:
    post({"model": model, "backend": backend, "led": "auto"})
    time.sleep(1.8)
    s = get()
    L = s["latency"]
    hat = s["hat"]
    print(
        f"{model:10s} {backend:3s} | total={L['total_ms']:6.2f}ms "
        f"(cap={L['capture_ms']:.2f} pre={L['preprocess_ms']:.2f} "
        f"inf={L['inference_ms']:.2f} post={L['postprocess_ms']:.2f}) | "
        f"budget={'PASS' if L['within_budget'] else 'OVER'} | "
        f"loop={s['loop_fps']:5.1f}fps cam={s['camera_fps']:5.1f}fps | "
        f"pred={s['prediction']['display_label']} | "
        f"LED={hat['led']['color']} | MIC_L={hat['mic']['left_dbfs']:.1f}dB MIC_R={hat['mic']['right_dbfs']:.1f}dB"
    )

post({"model": "gesture", "backend": "npu", "led": "auto"})
time.sleep(0.5)
with urllib.request.urlopen(f"{BASE}/snapshot.jpg", timeout=5) as r:
    open("/tmp/snap.jpg", "wb").write(r.read())
print("SNAPSHOT_SAVED")
