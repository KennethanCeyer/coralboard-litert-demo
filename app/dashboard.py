#!/usr/bin/env python3
"""Live Debug Info Web Dashboard & REST API for Coralboard LiteRT / Torq Demo.

Zero third-party web framework dependencies (uses Python stdlib ThreadingHTTPServer).
Accessible on PC via: adb forward tcp:8080 tcp:8080 -> http://localhost:8080
"""

from __future__ import annotations

import json
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Optional

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Coralboard LiteRT on Torq NPU — Live Debug Dashboard</title>
<style>
  :root {
    --bg: #0b1020; --card: #131a2e; --border: #243052;
    --text: #e6ecf8; --muted: #8ea0c7;
    --green: #22c55e; --red: #ef4444; --blue: #3b82f6;
    --amber: #f59e0b; --cyan: #06b6d4; --purple: #a855f7;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: var(--bg); color: var(--text); font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; padding: 16px; }
  header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 16px; padding-bottom: 12px; border-bottom: 1px solid var(--border); }
  h1 { font-size: 20px; font-weight: 700; }
  .subtitle { font-size: 12px; color: var(--muted); margin-top: 2px; }
  .pill { display: inline-flex; align-items: center; gap: 6px; padding: 5px 12px; border-radius: 999px; font-size: 12px; font-weight: 600; background: #1a2442; border: 1px solid var(--border); }
  .pill.npu { background: rgba(34,197,94,0.16); border-color: var(--green); color: #86efac; }
  .pill.cpu { background: rgba(245,158,11,0.16); border-color: var(--amber); color: #fde68a; }
  .pill.pass { background: rgba(34,197,94,0.18); border-color: var(--green); color: #86efac; }
  .pill.fail { background: rgba(239,68,68,0.18); border-color: var(--red); color: #fca5a5; }
  .grid { display: grid; grid-template-columns: 1.15fr 1fr; gap: 16px; }
  @media (max-width: 980px) { .grid { grid-template-columns: 1fr; } }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px; }
  .card h2 { font-size: 13px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); margin-bottom: 10px; display: flex; justify-content: space-between; align-items: center; }
  .video-wrap { position: relative; border-radius: 8px; overflow: hidden; background: #000; aspect-ratio: 4/3; }
  .video-wrap img { width: 100%; height: 100%; object-fit: contain; display: block; }
  .controls { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }
  button { cursor: pointer; background: #1d2846; color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 7px 12px; font-size: 12px; font-weight: 600; transition: 0.15s; }
  button:hover { background: #293861; }
  button.active { background: var(--blue); border-color: #60a5fa; color: #fff; }
  button.danger { background: rgba(239,68,68,0.2); border-color: var(--red); color: #fca5a5; }
  .stack { display: flex; flex-direction: column; gap: 14px; }
  .big-val { font-size: 28px; font-weight: 800; line-height: 1.1; }
  .kpi-row { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-bottom: 12px; }
  .kpi { background: #0e1529; border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; }
  .kpi .k { font-size: 11px; color: var(--muted); }
  .kpi .v { font-size: 18px; font-weight: 700; margin-top: 2px; }
  .bar-wrap { position: relative; height: 24px; background: #0a0f1f; border-radius: 6px; border: 1px solid var(--border); overflow: hidden; display: flex; }
  .seg { height: 100%; transition: width 0.12s linear; }
  .seg.cap { background: var(--cyan); }
  .seg.pre { background: var(--blue); }
  .seg.inf { background: var(--green); }
  .seg.inf.slow { background: var(--red); }
  .seg.post { background: var(--purple); }
  .budget-line { position: absolute; top: 0; bottom: 0; width: 2px; background: #f43f5e; z-index: 3; }
  .legend { display: flex; flex-wrap: wrap; gap: 12px; font-size: 11px; color: var(--muted); margin-top: 8px; }
  .dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 4px; vertical-align: middle; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td { padding: 7px 8px; border-bottom: 1px solid #1e2947; text-align: left; }
  th { color: var(--muted); font-weight: 600; }
  .led-orb { width: 28px; height: 28px; border-radius: 50%; border: 2px solid #475569; display: inline-block; vertical-align: middle; transition: 0.15s; }
  .vu-track { height: 10px; background: #0a0f1f; border-radius: 5px; overflow: hidden; border: 1px solid var(--border); flex: 1; }
  .vu-fill { height: 100%; background: linear-gradient(90deg, #22c55e, #f59e0b, #ef4444); width: 0%; transition: width 0.08s linear; }
  .row { display: flex; align-items: center; gap: 10px; margin-bottom: 8px; font-size: 12px; }
  .probs { display: flex; flex-direction: column; gap: 6px; margin-top: 8px; }
  .prob-row { display: flex; align-items: center; gap: 8px; font-size: 12px; }
  .prob-label { width: 115px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .prob-track { flex: 1; height: 8px; background: #0a0f1f; border-radius: 4px; overflow: hidden; }
  .prob-fill { height: 100%; background: var(--blue); }
  .flow { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; color: #cbd5e1; background: #0a0f1f; padding: 8px 10px; border-radius: 6px; border: 1px solid var(--border); line-height: 1.5; }
</style>
</head>
<body>
<header>
  <div>
    <h1>Coralboard SL2619 — Edge Device Serving on LiteRT</h1>
    <div class="subtitle">Synaptics Torq T1 / Coral NPU + OV5647 CSI Camera + Grinn Sensor HAT Live Telemetry</div>
  </div>
  <div style="display:flex; gap:8px; flex-wrap:wrap;">
    <span id="badge-backend" class="pill npu">Backend: TORQ NPU</span>
    <span id="badge-budget" class="pill pass">33.3ms Budget: PASS</span>
    <span id="badge-fps" class="pill">FPS: --</span>
  </div>
</header>

<div class="grid">
  <div class="stack">
    <div class="card">
      <h2>
        <span>OV5647 Camera Live Vision</span>
        <span id="cam-fps" style="color:#94a3b8;">CAM: -- fps</span>
      </h2>
      <div class="video-wrap">
        <img id="stream" src="/stream.mjpg" alt="OV5647 Live Stream">
      </div>
      <div class="controls">
        <button id="btn-npu" onclick="ctrl({backend:'npu'})">Torq NPU (torq)</button>
        <button id="btn-cpu" onclick="ctrl({backend:'cpu'})">Cortex-A55 CPU (local-task)</button>
        <button id="btn-gesture" onclick="ctrl({model:'gesture'})">Gesture Detection (Slide 17)</button>
        <button id="btn-mobilenet" onclick="ctrl({model:'mobilenet'})">MobileNetV2 224x224 (Slide 13)</button>
        <button onclick="ctrl({recalibrate_bg:true})">Recalibrate BG</button>
      </div>
    </div>

    <div class="card">
      <h2><span>Detection Result</span><span id="model-name" style="color:#cbd5e1;">--</span></h2>
      <div style="display:flex; justify-content:space-between; align-items:baseline;">
        <div id="pred-label" class="big-val">--</div>
        <div id="pred-conf" style="font-size:16px; color:var(--cyan); font-weight:700;">--%</div>
      </div>
      <div id="gate-info" style="font-size:11px; color:var(--muted); margin-top:4px;">Presence Gate: --</div>
      <div id="probs" class="probs"></div>
    </div>
  </div>

  <div class="stack">
    <div class="card">
      <h2>
        <span>Real-Time Latency Breakdown (30 fps = 33.3 ms Budget)</span>
        <span id="total-ms" style="font-size:14px; font-weight:700; color:#fff;">-- ms</span>
      </h2>
      <div class="kpi-row">
        <div class="kpi"><div class="k">Capture</div><div class="v" id="k-cap">--</div></div>
        <div class="kpi"><div class="k">Preprocess</div><div class="v" id="k-pre">--</div></div>
        <div class="kpi"><div class="k">Inference</div><div class="v" id="k-inf">--</div></div>
        <div class="kpi"><div class="k">Postprocess</div><div class="v" id="k-post">--</div></div>
      </div>
      <div class="bar-wrap" id="bar-wrap">
        <div id="seg-cap" class="seg cap"></div>
        <div id="seg-pre" class="seg pre"></div>
        <div id="seg-inf" class="seg inf"></div>
        <div id="seg-post" class="seg post"></div>
        <div id="budget-line" class="budget-line" title="33.3 ms (30 fps) Target"></div>
      </div>
      <div class="legend">
        <span><i class="dot" style="background:var(--cyan)"></i>Capture</span>
        <span><i class="dot" style="background:var(--blue)"></i>Preprocess</span>
        <span><i class="dot" style="background:var(--green)"></i>Inference</span>
        <span><i class="dot" style="background:var(--purple)"></i>Postprocess</span>
        <span style="margin-left:auto; color:#fda4af;">Red line = 33.3 ms target</span>
      </div>
    </div>

    <div class="card">
      <h2><span>NPU vs CPU Live Benchmark (Compiled via LiteRT -> TOSA -> Torq)</span></h2>
      <table>
        <thead>
          <tr><th>Model</th><th>Torq NPU</th><th>Cortex-A55 CPU</th><th>Speedup</th><th>33.3ms (NPU)</th></tr>
        </thead>
        <tbody id="bench-body"></tbody>
      </table>
      <div class="flow" id="pipeline-flow" style="margin-top:10px;">
        LiteRT (.tflite INT8) -> TOSA MLIR -> Torq Compiler (.vmfb) -> Torq / IREE Runtime
      </div>
    </div>

    <div class="card">
      <h2><span>Coral Dev Kit Sensor HAT — Live Hardware I/O</span></h2>
      <div class="row">
        <span id="led-orb" class="led-orb"></span>
        <div>
          <div style="font-weight:700;">RGB Status LED: <span id="led-text">off</span></div>
          <div style="font-size:11px; color:var(--muted);" id="led-bits">R=0 G=0 B=0 | Board NPU LED=0</div>
        </div>
      </div>
      <div class="controls" style="margin-top:4px; margin-bottom:12px;">
        <button onclick="ctrl({led:'auto'})">Auto</button>
        <button onclick="ctrl({led:'red'})">Red</button>
        <button onclick="ctrl({led:'green'})">Green</button>
        <button onclick="ctrl({led:'blue'})">Blue</button>
        <button onclick="ctrl({led:'yellow'})">Yellow</button>
        <button onclick="ctrl({led:'cyan'})">Cyan</button>
        <button onclick="ctrl({led:'magenta'})">Magenta</button>
        <button onclick="ctrl({led:'white'})">White</button>
        <button onclick="ctrl({led:'off'})">Off</button>
      </div>

      <div class="row" style="flex-wrap:wrap;">
        <div style="width:92px; color:var(--muted);">Active Buzzer</div>
        <button id="btn-mute" onclick="ctrl({toggle_mute:true})">Audio: ON</button>
        <button onclick="ctrl({beep:'wake'})">Wake</button>
        <button onclick="ctrl({beep:'rock'})">Rock</button>
        <button onclick="ctrl({beep:'paper'})">Paper</button>
        <button onclick="ctrl({beep:'scissor'})">Scissor</button>
        <button onclick="ctrl({beep:'sentiment_pos'})">Pos</button>
        <button onclick="ctrl({beep:'sentiment_neg'})">Neg</button>
      </div>
      <div class="row" style="font-size:11px; color:var(--muted); margin-top:-2px;">
        <span id="buzz-meta">MLT-9650 | ready</span>
      </div>

      <div class="row" style="margin-top:10px;">
        <div style="width:92px; color:var(--muted);">PDM Mic L</div>
        <div class="vu-track"><div id="vu-l" class="vu-fill"></div></div>
        <div id="db-l" style="width:62px; text-align:right; font-family:monospace;">-80 dB</div>
      </div>
      <div class="row">
        <div style="width:92px; color:var(--muted);">PDM Mic R</div>
        <div class="vu-track"><div id="vu-r" class="vu-fill"></div></div>
        <div id="db-r" style="width:62px; text-align:right; font-family:monospace;">-80 dB</div>
      </div>

      <div style="margin-top:10px; padding:10px; border-radius:8px; background:#0e1529; border:1px solid var(--border);">
        <div class="row" style="justify-content:space-between; margin-bottom:6px; flex-wrap:wrap;">
          <strong style="font-size:12px;">Voice + Edge LLM: Hey Coral -> EPD -> SenseVoice(KO) -> Gemma-3-270M</strong>
          <div style="display:flex; gap:6px;">
            <span id="llm-badge" class="pill" style="padding:3px 8px; font-size:11px;">LLM: LOADING</span>
            <span id="voice-phase" class="pill" style="padding:3px 9px; font-size:11px;">LOADING</span>
          </div>
        </div>
        <div class="row" style="justify-content:space-between; margin-bottom:6px;">
          <div>
            <div id="voice-text" style="font-size:14px; font-weight:700; color:#f8fafc;">Say "Hey Coral" (기분 / 사칙연산 / 단어 세기)...</div>
            <div id="voice-meta" style="font-size:11px; color:var(--muted); margin-top:2px;">긍정=초록 | 부정=빨강 | 중립=파랑 | 계산=노랑(N회 부저) | 카운트=보라(N회 부저)</div>
            <div id="llm-prev" style="font-size:11px; color:#94a3b8; margin-top:2px;">이전 기억 문장: (없음)</div>
          </div>
          <span id="voice-sent" class="pill" style="font-size:12px; white-space:nowrap;">READY</span>
        </div>
        <div class="row" style="margin-bottom:0; font-size:11px; color:var(--muted); flex-wrap:wrap;">
          <button onclick="ctrl({trigger_wake:true})" style="padding:5px 10px;">Test Wake</button>
          <button onclick="ctrl({test_utterance:'2+3은 몇이야?'})" style="padding:5px 8px;">2+3</button>
          <button onclick="ctrl({test_utterance:'6*2는 몇이야?'})" style="padding:5px 8px;">6x2</button>
          <span>Wakes: <strong id="wake-cnt" style="color:#fff;">0</strong></span>
          <span style="margin-left:auto;">Button (Short=NPU/CPU, Long=Mute): <strong id="btn-cnt" style="color:#fff;">0 / 0</strong></span>
        </div>
      </div>
    </div>
  </div>
</div>

<script>
const LED_HEX = {
  off: '#1e293b', red: '#ef4444', green: '#22c55e', blue: '#3b82f6',
  yellow: '#facc15', cyan: '#06b6d4', magenta: '#e879f9', white: '#f8fafc'
};

async function ctrl(payload) {
  await fetch('/api/control', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(payload)
  });
  poll();
}

function dbToPct(db) {
  return Math.max(0, Math.min(100, ((db + 75) / 75) * 100));
}

async function poll() {
  try {
    const r = await fetch('/api/status');
    const s = await r.json();

    const be = s.backend;
    const badgeBe = document.getElementById('badge-backend');
    badgeBe.textContent = be === 'npu' ? 'Backend: TORQ NPU' : 'Backend: CORTEX-A55 CPU';
    badgeBe.className = 'pill ' + be;
    document.getElementById('btn-npu').className = be === 'npu' ? 'active' : '';
    document.getElementById('btn-cpu').className = be === 'cpu' ? 'active' : '';

    document.getElementById('btn-gesture').className = s.model === 'gesture' ? 'active' : '';
    document.getElementById('btn-mobilenet').className = s.model === 'mobilenet' ? 'active' : '';

    const pass = s.latency.within_budget;
    const badgeBudget = document.getElementById('badge-budget');
    badgeBudget.textContent = pass ? '33.3ms Budget: PASS' : '33.3ms Budget: EXCEEDED';
    badgeBudget.className = 'pill ' + (pass ? 'pass' : 'fail');

    document.getElementById('badge-fps').textContent = 'Loop: ' + s.loop_fps.toFixed(1) + ' fps';
    document.getElementById('cam-fps').textContent = 'CAM: ' + s.camera_fps.toFixed(1) + ' fps (OV5647 NV12)';

    document.getElementById('model-name').textContent = s.model_spec.name;
    document.getElementById('pred-label').textContent = s.prediction.display_label;
    document.getElementById('pred-conf').textContent = (s.prediction.confidence * 100).toFixed(1) + '%';
    const gState = s.prediction.detected ? 'DETECTED' : 'IDLE (LED OFF)';
    document.getElementById('gate-info').textContent =
      `Presence Gate: ${gState} | skin=${((s.prediction.skin_ratio||0)*100).toFixed(1)}% | fg=${((s.prediction.fg_ratio||0)*100).toFixed(1)}% | valleys=${s.prediction.valleys||0} | solidity=${(s.prediction.solidity||0).toFixed(2)}`;

    const probsDiv = document.getElementById('probs');
    probsDiv.innerHTML = s.prediction.top_k.map(([k, v]) => `
      <div class="prob-row">
        <div class="prob-label">${k}</div>
        <div class="prob-track"><div class="prob-fill" style="width:${Math.max(0, Math.min(100, v*100)).toFixed(1)}%"></div></div>
        <div style="width:46px; text-align:right; font-family:monospace;">${(v*100).toFixed(1)}%</div>
      </div>`).join('');

    const L = s.latency;
    document.getElementById('total-ms').textContent = L.total_ms.toFixed(2) + ' ms';
    document.getElementById('k-cap').textContent = L.capture_ms.toFixed(2) + ' ms';
    document.getElementById('k-pre').textContent = L.preprocess_ms.toFixed(2) + ' ms';
    document.getElementById('k-inf').textContent = L.inference_ms.toFixed(2) + ' ms';
    document.getElementById('k-post').textContent = L.postprocess_ms.toFixed(2) + ' ms';

    const scaleMax = Math.max(40.0, L.total_ms * 1.12);
    document.getElementById('seg-cap').style.width = (L.capture_ms / scaleMax * 100) + '%';
    document.getElementById('seg-pre').style.width = (L.preprocess_ms / scaleMax * 100) + '%';
    const segInf = document.getElementById('seg-inf');
    segInf.style.width = (L.inference_ms / scaleMax * 100) + '%';
    segInf.className = 'seg inf' + (pass ? '' : ' slow');
    document.getElementById('seg-post').style.width = (L.postprocess_ms / scaleMax * 100) + '%';
    document.getElementById('budget-line').style.left = (33.33 / scaleMax * 100) + '%';

    const benchBody = document.getElementById('bench-body');
    benchBody.innerHTML = Object.entries(s.benchmarks).map(([k, b]) => `
      <tr style="${k === s.model ? 'background:#1a2442;' : ''}">
        <td><strong>${b.spec.name}</strong></td>
        <td style="color:#86efac; font-weight:700;">${b.npu_infer_ms.toFixed(2)} ms</td>
        <td style="color:#fde68a;">${b.cpu_infer_ms.toFixed(2)} ms</td>
        <td style="color:#38bdf8; font-weight:700;">${b.speedup.toFixed(1)}x</td>
        <td>${b.npu_total_ms <= 33.33 ? '<span style="color:#22c55e;">PASS</span>' : '<span style="color:#ef4444;">OVER</span>'}</td>
      </tr>`).join('');

    document.getElementById('pipeline-flow').textContent =
      `${s.model_spec.source_tflite} -> TOSA MLIR -> Torq Compiler -> ${s.backend === 'npu' ? s.model_spec.npu_vmfb : s.model_spec.cpu_vmfb} | In: ${s.model_spec.input_spec} | Out: ${s.model_spec.output_spec}`;

    const led = s.hat.led;
    const orb = document.getElementById('led-orb');
    const hex = LED_HEX[led.color] || '#1e293b';
    orb.style.background = hex;
    orb.style.boxShadow = led.color === 'off' ? 'none' : `0 0 14px ${hex}`;
    document.getElementById('led-text').textContent = led.color.toUpperCase() + (led.manual_locked ? ' (MANUAL)' : ' (AUTO)');
    document.getElementById('led-bits').textContent = `R=${led.r} G=${led.g} B=${led.b} | Board NPU LED=${led.npu_led}`;

    const buzz = s.hat.buzzer;
    const btnMute = document.getElementById('btn-mute');
    btnMute.textContent = buzz.muted ? 'Audio: MUTED' : (buzz.sounding ? 'Audio: BEEPING' : 'Audio: ON');
    btnMute.className = buzz.muted ? 'danger' : 'active';
    const evts = (buzz.recent_events || []).map(e => e.pattern).join(' -> ');
    document.getElementById('buzz-meta').textContent = `MLT-9650 | beeps=${buzz.beep_count} | last=${buzz.last_pattern}${evts ? ' | log: ' + evts : ''}`;

    const v = s.hat.voice || {};
    document.getElementById('vu-l').style.width = dbToPct(v.left_dbfs ?? -80) + '%';
    document.getElementById('vu-r').style.width = dbToPct(v.right_dbfs ?? -80) + '%';
    document.getElementById('db-l').textContent = (v.left_dbfs ?? -80).toFixed(1) + ' dB';
    document.getElementById('db-r').textContent = (v.right_dbfs ?? -80).toFixed(1) + ' dB';
    document.getElementById('wake-cnt').textContent = v.wake_count ?? 0;

    const vp = document.getElementById('voice-phase');
    const ph = v.phase || 'LOADING';
    vp.textContent = ph === 'LISTENING_EPD' ? (v.speech_detected ? 'SPEECH ACTIVE (EPD)' : 'LISTENING (EPD)') : ph;
    vp.className = 'pill ' + (ph === 'LISTENING_EPD' ? 'npu' : (ph === 'TRANSCRIBING' ? 'cpu' : ''));

    const llm = s.hat.llm || {};
    const lb = document.getElementById('llm-badge');
    const llmShort = (llm.model || 'Gemma-3-270M').replace('.gguf', '');
    lb.textContent = llm.ready ? `${llmShort}: READY` : `${llmShort}: LOADING`;
    lb.className = 'pill ' + (llm.ready ? 'npu' : 'cpu');
    const ana = v.analytics || {};
    const ic = ana.intents || {};
    document.getElementById('llm-prev').textContent =
      `이전 기억: ${llm.last_statement || '(없음)'} | 30초 감사: EPD ${ana.epd_ok||0}건 (계산 ${ic.calc||0} / 카운트 ${ic.count||0} / 감성 ${ic.sentiment||0}) · STT ${ana.avg_stt_ms||0}ms · LLM ${ana.avg_llm_ms||0}ms`;

    if (v.last_text) {
      document.getElementById('voice-text').textContent = v.last_text;
      document.getElementById('voice-meta').textContent =
        `intent=${v.last_intent || '-'} | STT ${v.last_infer_ms || 0}ms + LLM ${v.last_llm_ms || 0}ms | ${v.last_reason || ''}`;
    }
    const vs = document.getElementById('voice-sent');
    const intent = v.last_intent || 'none';
    const sent = v.last_sentiment || 'none';
    vs.style.borderColor = '';
    vs.style.color = '';
    if (intent === 'calc') {
      vs.textContent = `${v.last_answer_text} (Beep ${v.last_beep_count}x)`;
      vs.className = 'pill cpu';
    } else if (intent === 'count') {
      vs.textContent = `${v.last_answer_text} (Beep ${v.last_beep_count}x)`;
      vs.className = 'pill';
      vs.style.borderColor = '#d946ef';
      vs.style.color = '#f0abfc';
    } else if (sent === 'positive') {
      vs.textContent = 'POSITIVE (GREEN)';
      vs.className = 'pill pass';
    } else if (sent === 'negative') {
      vs.textContent = 'NEGATIVE (RED)';
      vs.className = 'pill fail';
    } else if (sent === 'neutral') {
      vs.textContent = 'NEUTRAL (BLUE)';
      vs.className = 'pill';
      vs.style.borderColor = '#3b82f6';
      vs.style.color = '#93c5fd';
    } else {
      vs.textContent = 'READY';
      vs.className = 'pill';
    }

    const btn = s.hat.button;
    document.getElementById('btn-cnt').textContent = `${btn.short_presses} short / ${btn.long_presses} long`;
  } catch (e) {}
}

setInterval(poll, 250);
poll();
</script>
</body>
</html>
"""


class DashboardServer:
    """Embedded HTTP server serving the live dashboard, MJPEG stream, and JSON control API."""

    def __init__(
        self,
        host: str,
        port: int,
        get_status_fn: Callable[[], dict],
        get_jpeg_fn: Callable[[], Optional[bytes]],
        control_fn: Callable[[dict], dict],
    ) -> None:
        self._host = host
        self._port = port
        self._get_status = get_status_fn
        self._get_jpeg = get_jpeg_fn
        self._control = control_fn
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return  # keep console clean

            def do_GET(self) -> None:
                if self.path == "/" or self.path.startswith("/?"):
                    body = DASHBOARD_HTML.encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/api/status":
                    body = json.dumps(parent._get_status()).encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path.startswith("/snapshot.jpg"):
                    jpg = parent._get_jpeg()
                    if jpg is None:
                        self.send_error(HTTPStatus.SERVICE_UNAVAILABLE, "No frame yet")
                        return
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(jpg)))
                    self.end_headers()
                    self.wfile.write(jpg)
                elif self.path.startswith("/stream.mjpg"):
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Age", "0")
                    self.send_header("Cache-Control", "no-cache, private")
                    self.send_header("Pragma", "no-cache")
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.end_headers()
                    try:
                        while True:
                            jpg = parent._get_jpeg()
                            if jpg is not None:
                                self.wfile.write(b"--frame\r\n")
                                self.wfile.write(b"Content-Type: image/jpeg\r\n")
                                self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii"))
                                self.wfile.write(jpg)
                                self.wfile.write(b"\r\n")
                            time.sleep(0.066)  # ~15 fps dashboard preview
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass
                else:
                    self.send_error(HTTPStatus.NOT_FOUND)

            def do_POST(self) -> None:
                if self.path != "/api/control":
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    payload = json.loads(raw.decode("utf-8"))
                except json.JSONDecodeError:
                    self.send_error(HTTPStatus.BAD_REQUEST)
                    return
                resp = parent._control(payload)
                body = json.dumps(resp).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        ThreadingHTTPServer.allow_reuse_address = True
        self._server = ThreadingHTTPServer((self._host, self._port), Handler)
        self._thread = threading.Thread(
            target=self._server.serve_forever, name="debug-http", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
