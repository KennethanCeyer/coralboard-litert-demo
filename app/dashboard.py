#!/usr/bin/env python3
"""Live Telemetry Web Dashboard & REST API for Coralboard SL2619 LiteRT / Torq Demo.

Zero third-party web framework dependencies (uses Python stdlib ThreadingHTTPServer).
Accessible on host via:
- macOS USB-C NCM: ssh -N -L 8090:127.0.0.1:8090 root@fe80::...%en8 -> http://127.0.0.1:8090
- Linux / WSL2 ADB: adb forward tcp:8090 tcp:8090 -> http://127.0.0.1:8090
"""

from __future__ import annotations

import json
import os
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Optional

DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Coralboard SL2619 · LiteRT on Torq NPU</title>
<style>
  :root {
    --bg: #ffffff;
    --surface: #f8f9fa;
    --surface-hover: #f1f3f4;
    --blue: #1a73e8;
    --blue-dark: #1557b0;
    --blue-soft: #e8f0fe;
    --blue-mid: #669df6;
    --ink: #202124;
    --ink-2: #5f6368;
    --ink-3: #80868b;
    --hairline: #eceff1;
    --green: #1e8e3e;
    --green-soft: #e6f4ea;
    --red: #d93025;
    --red-soft: #fce8e6;
    --amber: #e37400;
    --amber-soft: #fef7e0;
  }

  * { box-sizing: border-box; margin: 0; padding: 0; }

  body {
    background: var(--bg);
    color: var(--ink);
    font-family: "Google Sans", "Product Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Noto Sans KR", sans-serif;
    -webkit-font-smoothing: antialiased;
    line-height: 1.45;
  }

  .wrap {
    max-width: 1320px;
    margin: 0 auto;
    padding: 24px 32px 48px;
  }

  /* Header */
  header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    padding-bottom: 24px;
    margin-bottom: 28px;
    border-bottom: 1px solid var(--hairline);
  }

  .brand {
    display: flex;
    align-items: center;
    gap: 14px;
  }

  .brand-logo {
    height: 44px;
    width: auto;
    object-fit: contain;
    filter: drop-shadow(0 2px 6px rgba(32, 33, 36, 0.12));
  }

  .brand h1 {
    font-size: 20px;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: var(--ink);
  }

  .brand .sub {
    font-size: 13px;
    color: var(--ink-2);
    margin-top: 1px;
  }

  .status-strip {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 20px;
    font-size: 13px;
    color: var(--ink-2);
  }

  .status-item {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    font-weight: 500;
    font-variant-numeric: tabular-nums;
  }

  .dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--blue);
    display: inline-block;
  }
  .dot.green { background: var(--green); }
  .dot.amber { background: var(--amber); }
  .dot.red { background: var(--red); }

  /* Two-column editorial grid */
  .main-grid {
    display: grid;
    grid-template-columns: minmax(0, 1fr) minmax(0, 1.18fr);
    gap: 44px;
    align-items: start;
  }

  .secondary-grid {
    display: grid;
    grid-template-columns: minmax(0, 1.12fr) minmax(0, 1fr);
    gap: 44px;
    margin-top: 44px;
    align-items: start;
  }

  @media (max-width: 980px) {
    .wrap { padding: 18px 18px 36px; }
    .main-grid, .secondary-grid { grid-template-columns: 1fr; gap: 32px; }
  }

  .section-head {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: 14px;
  }

  .section-title {
    font-size: 13px;
    font-weight: 600;
    letter-spacing: 0.01em;
    color: var(--ink-2);
  }

  .section-meta {
    font-size: 12px;
    color: var(--ink-3);
    font-variant-numeric: tabular-nums;
  }

  /* Camera Vision */
  .video-frame {
    position: relative;
    border-radius: 16px;
    overflow: hidden;
    background: #111318;
    aspect-ratio: 4 / 3;
  }

  .video-frame img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
  }

  .landmark-svg {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    pointer-events: none;
  }

  .video-tag {
    position: absolute;
    top: 12px;
    left: 12px;
    background: rgba(255, 255, 255, 0.92);
    backdrop-filter: blur(8px);
    color: var(--ink);
    font-size: 12px;
    font-weight: 600;
    padding: 4px 10px;
    border-radius: 999px;
    font-variant-numeric: tabular-nums;
  }

  .control-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    margin-top: 14px;
  }

  .seg-group {
    display: inline-flex;
    background: var(--surface);
    padding: 3px;
    border-radius: 999px;
    gap: 2px;
  }

  button {
    font-family: inherit;
    cursor: pointer;
    border: none;
    background: transparent;
    color: var(--ink-2);
    font-size: 12.5px;
    font-weight: 500;
    padding: 6px 13px;
    border-radius: 999px;
    transition: background 0.15s ease, color 0.15s ease;
  }

  button:hover {
    background: var(--surface-hover);
    color: var(--ink);
  }

  button.active {
    background: var(--blue);
    color: #ffffff;
  }

  button.active:hover {
    background: var(--blue-dark);
    color: #ffffff;
  }

  button.subtle {
    background: var(--surface);
    color: var(--ink-2);
  }

  button.subtle:hover {
    background: var(--blue-soft);
    color: var(--blue);
  }

  button.danger-soft {
    background: var(--red-soft);
    color: var(--red);
  }

  /* Inline Detection Readout (no box) */
  .prediction-block {
    margin-top: 20px;
  }

  .prediction-top {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 12px;
  }

  .pred-label {
    font-size: 24px;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: var(--ink);
  }

  .pred-conf {
    font-size: 16px;
    font-weight: 600;
    color: var(--blue);
    font-variant-numeric: tabular-nums;
  }

  .pred-sub {
    font-size: 12px;
    color: var(--ink-3);
    margin-top: 2px;
    font-variant-numeric: tabular-nums;
  }

  .probs {
    display: flex;
    flex-direction: column;
    gap: 7px;
    margin-top: 12px;
  }

  .prob-row {
    display: grid;
    grid-template-columns: 96px 1fr 48px;
    align-items: center;
    gap: 10px;
    font-size: 12px;
    color: var(--ink-2);
  }

  .prob-name {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }

  .prob-track {
    height: 6px;
    border-radius: 999px;
    background: var(--surface-hover);
    overflow: hidden;
  }

  .prob-fill {
    height: 100%;
    border-radius: 999px;
    background: var(--blue);
    transition: width 0.14s linear;
  }

  .prob-val {
    text-align: right;
    font-variant-numeric: tabular-nums;
    color: var(--ink-3);
  }

  /* Headline Metrics (borderless) */
  .metrics-row {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 16px;
    margin-bottom: 18px;
  }

  .metric .label {
    font-size: 12px;
    color: var(--ink-3);
  }

  .metric .value {
    font-size: 26px;
    font-weight: 600;
    letter-spacing: -0.025em;
    color: var(--ink);
    font-variant-numeric: tabular-nums;
    margin-top: 2px;
  }

  .metric .value.accent {
    color: var(--blue);
  }

  .metric .unit {
    font-size: 13px;
    font-weight: 500;
    color: var(--ink-3);
    margin-left: 2px;
  }

  /* Range Chart */
  .chart-surface {
    position: relative;
    background: var(--surface);
    border-radius: 16px;
    padding: 16px 16px 12px;
  }

  .chart-toolbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 10px;
  }

  .chart-legend {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 14px;
    font-size: 12px;
    color: var(--ink-2);
  }

  .swatch {
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 3px;
    margin-right: 5px;
    vertical-align: -1px;
  }

  .chart-wrap {
    position: relative;
    height: 220px;
    width: 100%;
  }

  #range-chart {
    width: 100%;
    height: 100%;
    display: block;
  }

  .chart-tooltip {
    position: absolute;
    pointer-events: none;
    display: none;
    background: rgba(255, 255, 255, 0.96);
    color: var(--ink);
    padding: 8px 11px;
    border-radius: 10px;
    box-shadow: 0 6px 20px rgba(32, 33, 36, 0.14);
    font-size: 11.5px;
    line-height: 1.5;
    font-variant-numeric: tabular-nums;
    z-index: 5;
    min-width: 164px;
  }

  /* Stage Breakdown Bar */
  .stage-wrap {
    margin-top: 16px;
  }

  .stage-bar {
    position: relative;
    height: 8px;
    border-radius: 999px;
    background: var(--surface-hover);
    overflow: hidden;
    display: flex;
  }

  .stage-seg {
    height: 100%;
    transition: width 0.14s linear;
  }

  .stage-cap { background: #a8c7fa; }
  .stage-pre { background: #669df6; }
  .stage-inf { background: #1a73e8; }
  .stage-inf.slow { background: var(--red); }
  .stage-post { background: #174ea6; }

  .stage-labels {
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    margin-top: 8px;
    font-size: 12px;
    color: var(--ink-2);
    font-variant-numeric: tabular-nums;
  }

  /* Compact Comparison Table (minimal hairlines) */
  table.clean-table {
    width: 100%;
    border-collapse: collapse;
    margin-top: 22px;
    font-size: 13px;
    font-variant-numeric: tabular-nums;
  }

  table.clean-table th {
    text-align: left;
    font-size: 11.5px;
    font-weight: 500;
    color: var(--ink-3);
    padding: 6px 0 8px;
  }

  table.clean-table td {
    padding: 9px 0;
    border-top: 1px solid var(--hairline);
    color: var(--ink);
  }

  table.clean-table tr.active-row td:first-child {
    color: var(--blue);
    font-weight: 600;
  }

  .num-blue { color: var(--blue); font-weight: 600; }
  .num-muted { color: var(--ink-2); }
  .tag-pass { color: var(--green); font-weight: 600; font-size: 12px; }
  .tag-over { color: var(--red); font-weight: 600; font-size: 12px; }

  /* Live LLM Token Stream */
  .llm-surface {
    background: var(--surface);
    border-radius: 16px;
    padding: 18px 20px;
  }

  .llm-stats {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 14px;
    font-size: 12px;
    color: var(--ink-2);
    font-variant-numeric: tabular-nums;
    margin-bottom: 12px;
  }

  .pulse-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--ink-3);
    display: inline-block;
    margin-right: 6px;
  }

  .pulse-dot.ready { background: var(--green); }
  .pulse-dot.live {
    background: var(--blue);
    animation: pulseBlue 1s infinite;
  }

  @keyframes pulseBlue {
    0% { box-shadow: 0 0 0 0 rgba(26, 115, 232, 0.55); }
    70% { box-shadow: 0 0 0 8px rgba(26, 115, 232, 0); }
    100% { box-shadow: 0 0 0 0 rgba(26, 115, 232, 0); }
  }

  .llm-prompt-echo {
    font-size: 12.5px;
    color: var(--ink-3);
    margin-bottom: 8px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  .llm-output {
    min-height: 76px;
    font-size: 15.5px;
    line-height: 1.6;
    color: var(--ink);
    white-space: pre-wrap;
    word-break: break-word;
  }

  .llm-output.placeholder {
    color: var(--ink-3);
    font-size: 14px;
  }

  .caret {
    display: inline-block;
    width: 2px;
    height: 1em;
    background: var(--blue);
    vertical-align: -2px;
    margin-left: 2px;
    animation: blink 0.8s steps(2, start) infinite;
  }

  @keyframes blink {
    to { opacity: 0; }
  }

  .token-tape {
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
    margin-top: 12px;
    min-height: 22px;
  }

  .tok-chip {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11px;
    color: var(--blue-dark);
    background: var(--blue-soft);
    padding: 2px 6px;
    border-radius: 5px;
    animation: tokIn 0.18s ease-out;
  }

  @keyframes tokIn {
    from { opacity: 0; transform: translateY(2px); }
    to { opacity: 1; transform: translateY(0); }
  }

  .prompt-form {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-top: 14px;
    background: #ffffff;
    border-radius: 999px;
    padding: 4px 4px 4px 16px;
    box-shadow: 0 1px 4px rgba(32, 33, 36, 0.08), inset 0 0 0 1px #e0e3e7;
  }

  .prompt-form:focus-within {
    box-shadow: 0 2px 8px rgba(26, 115, 232, 0.16), inset 0 0 0 1.5px var(--blue);
  }

  .prompt-form input {
    flex: 1;
    border: none;
    outline: none;
    background: transparent;
    font-family: inherit;
    font-size: 13.5px;
    color: var(--ink);
  }

  .prompt-form input::placeholder {
    color: var(--ink-3);
  }

  .quick-chips {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
    margin-top: 10px;
  }

  .quick-chips button {
    font-size: 12px;
    padding: 5px 11px;
    background: var(--surface);
    color: var(--ink-2);
  }

  .quick-chips button:hover {
    background: var(--blue-soft);
    color: var(--blue);
  }

  /* Voice & Sensor HAT */
  .voice-summary {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: 14px;
  }

  .voice-utterance {
    font-size: 17px;
    font-weight: 600;
    color: var(--ink);
  }

  .voice-answer {
    font-size: 13px;
    font-weight: 600;
    color: var(--blue);
    white-space: nowrap;
  }

  .vu-row {
    display: grid;
    grid-template-columns: 44px 1fr 56px;
    align-items: center;
    gap: 10px;
    font-size: 12px;
    color: var(--ink-2);
    margin-bottom: 7px;
    font-variant-numeric: tabular-nums;
  }

  .vu-track {
    height: 6px;
    border-radius: 999px;
    background: var(--surface-hover);
    overflow: hidden;
  }

  .vu-fill {
    height: 100%;
    border-radius: 999px;
    background: var(--blue);
    width: 0%;
    transition: width 0.08s linear;
  }

  .hat-row {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
    margin-top: 18px;
  }

  .hat-label {
    font-size: 12px;
    font-weight: 500;
    color: var(--ink-3);
    min-width: 64px;
  }

  .led-swatches {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
  }

  .led-dot-btn {
    width: 22px;
    height: 22px;
    padding: 0;
    border-radius: 50%;
    border: 2px solid transparent;
    transition: transform 0.12s ease, box-shadow 0.12s ease;
  }

  .led-dot-btn:hover {
    transform: scale(1.14);
  }

  .led-dot-btn.selected {
    box-shadow: 0 0 0 2px #ffffff, 0 0 0 4px var(--blue);
  }

  .foot-note {
    margin-top: 14px;
    font-size: 12px;
    color: var(--ink-3);
    font-variant-numeric: tabular-nums;
  }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="brand">
      <img class="brand-logo" src="/assets/coralboard.png" alt="Coralboard SL2619" onerror="this.style.display='none'">
      <div>
        <h1>Coralboard SL2619</h1>
        <div class="sub">LiteRT on Synaptics Torq NPU · SenseVoice STT · Gemma 3 270M</div>
      </div>
    </div>
    <div class="status-strip">
      <span class="status-item"><i id="dot-conn" class="dot green"></i><span id="lbl-conn">Connected</span></span>
      <span class="status-item"><i id="dot-backend" class="dot"></i><span id="lbl-backend">Torq NPU</span></span>
      <span class="status-item"><i id="dot-budget" class="dot green"></i><span id="lbl-budget">33.3 ms pass</span></span>
      <span class="status-item" id="lbl-fps">-- fps</span>
      <span class="status-item"><i id="dot-voice" class="dot"></i><span id="lbl-voice">Voice loading</span></span>
    </div>
  </header>

  <section class="main-grid">
    <!-- Left: Live Camera & Vision Output -->
    <div>
      <div class="section-head">
        <span class="section-title">OV5647 Vision Feed</span>
        <span class="section-meta" id="cam-fps">CAM -- fps · NV12</span>
      </div>

      <div class="video-frame">
        <img id="stream" src="/stream.mjpg" alt="OV5647 Live Feed">
        <svg id="landmark-svg" class="landmark-svg" viewBox="0 0 640 480" preserveAspectRatio="none"></svg>
      </div>

      <div class="control-bar">
        <div class="seg-group" role="group" aria-label="Backend">
          <button id="btn-npu" class="active" onclick="ctrl({backend:'npu'})">Torq NPU</button>
          <button id="btn-cpu" onclick="ctrl({backend:'cpu'})">Cortex-A55 CPU</button>
        </div>
        <div class="seg-group" role="group" aria-label="Vision Model">
          <button id="btn-gesture" class="active" onclick="ctrl({model:'gesture'})">Gesture</button>
          <button id="btn-mobilenet" onclick="ctrl({model:'mobilenet'})">MobileNetV2</button>
        </div>
        <button id="btn-landmarks" class="active" onclick="toggleLandmarks()">Landmarks</button>
        <button class="subtle" onclick="ctrl({recalibrate_bg:true})">Recalibrate BG</button>
      </div>

      <div class="prediction-block">
        <div class="prediction-top">
          <div id="pred-label" class="pred-label">Starting…</div>
          <div id="pred-conf" class="pred-conf">--%</div>
        </div>
        <div id="gate-info" class="pred-sub">Waiting for camera frames…</div>
        <div id="probs" class="probs"></div>
      </div>
    </div>

    <!-- Right: Time-Series Performance Range Chart & Latency -->
    <div>
      <div class="section-head">
        <span class="section-title">Performance Telemetry</span>
        <span class="section-meta" id="model-spec-meta">rps_int8_npu.vmfb</span>
      </div>

      <div class="metrics-row">
        <div class="metric">
          <div class="label">Inference</div>
          <div class="value accent"><span id="m-inf">--</span><span class="unit">ms</span></div>
        </div>
        <div class="metric">
          <div class="label">Total Frame</div>
          <div class="value"><span id="m-tot">--</span><span class="unit">ms</span></div>
        </div>
        <div class="metric">
          <div class="label">Loop Rate</div>
          <div class="value"><span id="m-fps">--</span><span class="unit">fps</span></div>
        </div>
        <div class="metric">
          <div class="label">NPU Speedup</div>
          <div class="value accent"><span id="m-speedup">--</span><span class="unit">x</span></div>
        </div>
      </div>

      <div class="chart-surface">
        <div class="chart-toolbar">
          <div class="chart-legend">
            <span><i class="swatch" style="background:rgba(26,115,232,0.22)"></i>Min–Max Range</span>
            <span><i class="swatch" style="background:#1a73e8"></i>Inference Avg</span>
            <span><i class="swatch" style="background:#669df6"></i>Total Avg</span>
            <span><i class="swatch" style="background:#d93025; height:2px; vertical-align:3px;"></i>33.3 ms Budget</span>
          </div>
          <div class="seg-group">
            <button id="cm-both" class="active" onclick="setChartMode('both')">Both</button>
            <button id="cm-inf" onclick="setChartMode('inf')">Inference</button>
            <button id="cm-tot" onclick="setChartMode('tot')">Total</button>
          </div>
        </div>
        <div class="chart-wrap" id="chart-wrap">
          <canvas id="range-chart"></canvas>
          <div id="chart-tooltip" class="chart-tooltip"></div>
        </div>
      </div>

      <div class="stage-wrap">
        <div class="stage-bar">
          <div id="seg-cap" class="stage-seg stage-cap"></div>
          <div id="seg-pre" class="stage-seg stage-pre"></div>
          <div id="seg-inf" class="stage-seg stage-inf"></div>
          <div id="seg-post" class="stage-seg stage-post"></div>
        </div>
        <div class="stage-labels">
          <span>Capture <strong id="k-cap">--</strong></span>
          <span>Preprocess <strong id="k-pre">--</strong></span>
          <span>Inference <strong id="k-inf">--</strong></span>
          <span>Post <strong id="k-post">--</strong></span>
        </div>
      </div>

      <table class="clean-table">
        <thead>
          <tr>
            <th>Model</th>
            <th>Torq NPU</th>
            <th>A55 CPU</th>
            <th>Speedup</th>
            <th>30 fps</th>
          </tr>
        </thead>
        <tbody id="bench-body"></tbody>
      </table>
    </div>
  </section>

  <section class="secondary-grid">
    <!-- Left: Real-Time Gemma 3 270M Token Generation -->
    <div>
      <div class="section-head">
        <span class="section-title">Gemma 3 270M · Live Token Generation</span>
        <div class="seg-group">
          <button id="lm-stream" class="active" onclick="setLlmInputMode('stream')">Free Stream</button>
          <button id="lm-router" onclick="setLlmInputMode('router')">Voice Router</button>
        </div>
      </div>

      <div class="llm-surface">
        <div class="llm-stats">
          <span><i id="llm-pulse" class="pulse-dot"></i><strong id="llm-status-txt">Loading</strong></span>
          <span>Tokens <strong id="llm-tok-cnt">0</strong></span>
          <span>Speed <strong id="llm-tok-s">-- tok/s</strong></span>
          <span>TTFT <strong id="llm-ttft">-- ms</strong></span>
          <span id="llm-elapsed" style="margin-left:auto; color:var(--ink-3);">--</span>
        </div>

        <div id="llm-prompt-echo" class="llm-prompt-echo">Say "Hey Coral" or enter a prompt below to stream tokens live from llama-server.</div>
        <div id="llm-output" class="llm-output placeholder">Waiting for generation…</div>
        <div id="token-tape" class="token-tape"></div>

        <form class="prompt-form" onsubmit="submitPrompt(event)">
          <input id="prompt-input" type="text" placeholder="Ask Gemma 3 270M to watch live token generation…" autocomplete="off">
          <button id="btn-send" type="submit" class="active">Run</button>
        </form>

        <div class="quick-chips">
          <button type="button" onclick="runQuick('stream', 'Explain Edge AI in one clear sentence.')">Explain Edge AI</button>
          <button type="button" onclick="runQuick('stream', '코랄보드 엣지 AI의 장점 3가지를 짧게 알려줘.')">코랄보드 장점</button>
          <button type="button" onclick="runQuick('router', '이 더하기 삼은 몇이야?')">Router: 2+3</button>
          <button type="button" onclick="runQuick('router', '오늘 기분 정말 좋다')">Router: 긍정 감성</button>
        </div>
      </div>
    </div>

    <!-- Right: Voice Pipeline & Sensor HAT I/O -->
    <div>
      <div class="section-head">
        <span class="section-title">Voice Pipeline &amp; Sensor HAT</span>
        <span class="section-meta" id="voice-audit-meta">Wakes 0 · Button 0/0</span>
      </div>

      <div class="voice-summary">
        <div id="voice-text" class="voice-utterance">Say "Hey Coral"…</div>
        <div id="voice-answer" class="voice-answer">READY</div>
      </div>
      <div id="voice-sub" class="pred-sub" style="margin-bottom:14px;">
        Wake word → Silero VAD → SenseVoice INT8 (KO) → Gemma 3 270M
      </div>

      <div class="vu-row">
        <span>Mic L</span>
        <div class="vu-track"><div id="vu-l" class="vu-fill"></div></div>
        <span id="db-l" style="text-align:right;">-80 dB</span>
      </div>
      <div class="vu-row">
        <span>Mic R</span>
        <div class="vu-track"><div id="vu-r" class="vu-fill"></div></div>
        <span id="db-r" style="text-align:right;">-80 dB</span>
      </div>

      <div class="hat-row">
        <span class="hat-label">RGB LED</span>
        <div class="led-swatches" id="led-swatches">
          <button class="subtle" id="led-auto" onclick="ctrl({led:'auto'})" style="padding:4px 10px; font-size:12px;">Auto</button>
          <button class="led-dot-btn" data-c="red" style="background:#ea4335" title="Red" onclick="ctrl({led:'red'})"></button>
          <button class="led-dot-btn" data-c="green" style="background:#34a853" title="Green" onclick="ctrl({led:'green'})"></button>
          <button class="led-dot-btn" data-c="blue" style="background:#1a73e8" title="Blue" onclick="ctrl({led:'blue'})"></button>
          <button class="led-dot-btn" data-c="yellow" style="background:#fbbc04" title="Yellow" onclick="ctrl({led:'yellow'})"></button>
          <button class="led-dot-btn" data-c="cyan" style="background:#24c1e0" title="Cyan" onclick="ctrl({led:'cyan'})"></button>
          <button class="led-dot-btn" data-c="magenta" style="background:#a142f4" title="Magenta" onclick="ctrl({led:'magenta'})"></button>
          <button class="led-dot-btn" data-c="white" style="background:#f1f3f4; border-color:#dadce0" title="White" onclick="ctrl({led:'white'})"></button>
          <button class="led-dot-btn" data-c="off" style="background:#202124" title="Off" onclick="ctrl({led:'off'})"></button>
        </div>
        <span id="led-state-txt" class="section-meta">OFF</span>
      </div>

      <div class="hat-row">
        <span class="hat-label">Buzzer</span>
        <button id="btn-mute" class="subtle" onclick="ctrl({toggle_mute:true})">Audio ON</button>
        <button id="btn-gbeep" class="subtle" onclick="ctrl({toggle_gesture_beep:true})">Gesture Beep: OFF</button>
        <button class="subtle" onclick="ctrl({trigger_wake:true})">Wake Chime</button>
        <button class="subtle" onclick="ctrl({beep:'rock'})">Test Beep</button>
      </div>

      <div id="hat-foot" class="foot-note">MLT-9650 ready · Short button = NPU/CPU · Long button = Mute</div>
    </div>
  </section>
</div>

<script>
let chartMode = 'both';
let llmInputMode = 'stream';
let showLandmarks = true;
let lastSeries = [];
let hoverIdx = -1;
let pollTimer = null;
let currentInterval = 260;
let pollInFlight = false;
let wasOffline = false;
let lastSessionId = null;
let failStreak = 0;
let streamRetryTimer = null;

function toggleLandmarks() {
  showLandmarks = !showLandmarks;
  const btn = document.getElementById('btn-landmarks');
  if (btn) btn.className = showLandmarks ? 'active' : 'subtle';
  if (!showLandmarks) {
    const svg = document.getElementById('landmark-svg');
    if (svg) svg.innerHTML = '';
  }
}

function renderLandmarks(lm, detected) {
  const svg = document.getElementById('landmark-svg');
  if (!svg) return;
  if (!showLandmarks || !lm || !lm.palm) {
    svg.innerHTML = '';
    return;
  }
  const W = 640, H = 480;
  const px = lm.palm[0] * W, py = lm.palm[1] * H;
  const parts = [];

  if (lm.contour && lm.contour.length >= 3) {
    const pts = lm.contour.map(([x, y]) => `${(x * W).toFixed(1)},${(y * H).toFixed(1)}`).join(' ');
    parts.push(`<polygon points="${pts}" fill="rgba(26,115,232,0.10)" stroke="rgba(26,115,232,0.72)" stroke-width="2" stroke-linejoin="round"/>`);
  }

  // Inscribed palm reference circle (shows exact finger-extension threshold)
  if (lm.palm_r && lm.palm_r > 0.01) {
    const pr = lm.palm_r * W;
    parts.push(`<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="${pr.toFixed(1)}" fill="none" stroke="rgba(26,115,232,0.38)" stroke-width="1.5" stroke-dasharray="4 4"/>`);
  }

  // Skeleton rays from palm center -> fingertip / knuckle points
  for (const [tx, ty] of (lm.tips || [])) {
    const x = tx * W, y = ty * H;
    parts.push(`<line x1="${px.toFixed(1)}" y1="${py.toFixed(1)}" x2="${x.toFixed(1)}" y2="${y.toFixed(1)}" stroke="#1a73e8" stroke-width="2.5" stroke-linecap="round" opacity="0.9"/>`);
  }

  // Inter-finger valley landmarks
  for (const [vx, vy] of (lm.valleys || [])) {
    const x = vx * W, y = vy * H;
    parts.push(`<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="4.5" fill="#669df6" stroke="#ffffff" stroke-width="1.8"/>`);
  }

  // Fingertip / outer keypoint landmarks
  for (const [tx, ty] of (lm.tips || [])) {
    const x = tx * W, y = ty * H;
    parts.push(`<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="6" fill="#1a73e8" stroke="#ffffff" stroke-width="2"/>`);
  }

  // Palm anchor center
  parts.push(`<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="7" fill="${detected ? '#1557b0' : '#5f6368'}" stroke="#ffffff" stroke-width="2.2"/>`);
  svg.innerHTML = parts.join('');
}

function reloadStream() {
  const img = document.getElementById('stream');
  if (!img) return;
  img.src = '/stream.mjpg?r=' + Date.now();
}

const streamImg = document.getElementById('stream');
if (streamImg) {
  streamImg.addEventListener('error', () => {
    if (streamRetryTimer) return;
    streamRetryTimer = setTimeout(() => {
      streamRetryTimer = null;
      if (!wasOffline) reloadStream();
    }, 1800);
  });
}

function setChartMode(mode) {
  chartMode = mode;
  document.getElementById('cm-both').className = mode === 'both' ? 'active' : '';
  document.getElementById('cm-inf').className = mode === 'inf' ? 'active' : '';
  document.getElementById('cm-tot').className = mode === 'tot' ? 'active' : '';
  drawRangeChart(lastSeries);
}

function setLlmInputMode(mode) {
  llmInputMode = mode;
  document.getElementById('lm-stream').className = mode === 'stream' ? 'active' : '';
  document.getElementById('lm-router').className = mode === 'router' ? 'active' : '';
  const inp = document.getElementById('prompt-input');
  inp.placeholder = mode === 'stream'
    ? 'Ask Gemma 3 270M to watch live token generation…'
    : 'Test Korean math, word-count, or sentiment router (+ LED/Buzzer)…';
}

async function ctrl(payload) {
  try {
    await fetch('/api/control', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(payload)
    });
  } catch (e) {}
  poll();
}

function submitPrompt(ev) {
  ev.preventDefault();
  const inp = document.getElementById('prompt-input');
  const text = (inp.value || '').trim();
  if (!text) return;
  inp.value = '';
  if (llmInputMode === 'stream') {
    ctrl({llm_prompt: text, max_tokens: 48});
  } else {
    ctrl({test_utterance: text});
  }
}

function runQuick(mode, text) {
  setLlmInputMode(mode);
  if (mode === 'stream') {
    ctrl({llm_prompt: text, max_tokens: 48});
  } else {
    ctrl({test_utterance: text});
  }
}

function dbToPct(db) {
  return Math.max(0, Math.min(100, ((db + 75) / 75) * 100));
}

function escHtml(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

/* High-DPI Canvas Time-Series Range Chart */
const canvas = document.getElementById('range-chart');
const chartWrap = document.getElementById('chart-wrap');
const tooltip = document.getElementById('chart-tooltip');

chartWrap.addEventListener('mousemove', (e) => {
  if (!lastSeries.length) return;
  const rect = canvas.getBoundingClientRect();
  const padL = 42, padR = 14;
  const x = e.clientX - rect.left;
  const plotW = rect.width - padL - padR;
  if (plotW <= 0) return;
  const ratio = Math.max(0, Math.min(1, (x - padL) / plotW));
  hoverIdx = Math.round(ratio * (lastSeries.length - 1));
  drawRangeChart(lastSeries);
  const pt = lastSeries[hoverIdx];
  if (pt) {
    const dt = new Date(pt.t * 1000);
    const tsStr = dt.toTimeString().slice(0, 8);
    tooltip.style.display = 'block';
    tooltip.innerHTML =
      `<div style="font-weight:600; color:#1a73e8; margin-bottom:2px;">${tsStr} · ${pt.backend.toUpperCase()} (${pt.model})</div>` +
      `<div>Inf: <strong>${pt.inf_avg.toFixed(2)}</strong> ms <span style="color:#80868b;">(${pt.inf_min.toFixed(1)}–${pt.inf_max.toFixed(1)})</span></div>` +
      `<div>Total: <strong>${pt.tot_avg.toFixed(2)}</strong> ms <span style="color:#80868b;">(${pt.tot_min.toFixed(1)}–${pt.tot_max.toFixed(1)})</span></div>` +
      `<div>Loop: <strong>${pt.fps.toFixed(1)}</strong> fps · ${pt.n} frames</div>`;
    const tipW = tooltip.offsetWidth || 170;
    const left = Math.min(rect.width - tipW - 8, Math.max(8, x + 14));
    tooltip.style.left = left + 'px';
    tooltip.style.top = '10px';
  }
});

chartWrap.addEventListener('mouseleave', () => {
  hoverIdx = -1;
  tooltip.style.display = 'none';
  drawRangeChart(lastSeries);
});

function drawRangeChart(series) {
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  if (rect.width < 10 || rect.height < 10) return;
  const w = Math.round(rect.width * dpr);
  const h = Math.round(rect.height * dpr);
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext('2d');
  ctx.save();
  ctx.scale(dpr, dpr);
  const W = rect.width;
  const H = rect.height;
  ctx.clearRect(0, 0, W, H);

  const padL = 42, padR = 14, padT = 10, padB = 22;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  if (!series || series.length < 2) {
    ctx.fillStyle = '#80868b';
    ctx.font = '12px -apple-system, BlinkMacSystemFont, sans-serif';
    ctx.fillText('Collecting live time-series samples…', padL, padT + plotH / 2);
    ctx.restore();
    return;
  }

  let maxVal = 36;
  for (const p of series) {
    if (chartMode === 'inf') {
      maxVal = Math.max(maxVal, p.inf_max * 1.18);
    } else {
      maxVal = Math.max(maxVal, p.tot_max * 1.15);
    }
  }
  if (chartMode === 'inf') {
    const infPeak = Math.max(...series.map(p => p.inf_max));
    maxVal = Math.max(10, infPeak < 20 ? Math.ceil(infPeak * 1.35 / 5) * 5 : Math.ceil(infPeak * 1.15 / 10) * 10);
  } else {
    maxVal = Math.ceil(maxVal / 10) * 10;
  }

  const xOf = (i) => padL + (i / (series.length - 1)) * plotW;
  const yOf = (v) => padT + plotH - (Math.min(v, maxVal) / maxVal) * plotH;

  // Subtle amber wash where CPU backend ran
  for (let i = 0; i < series.length; i++) {
    if (series[i].backend === 'cpu') {
      const x0 = i === 0 ? xOf(0) : (xOf(i - 1) + xOf(i)) / 2;
      const x1 = i === series.length - 1 ? xOf(i) : (xOf(i) + xOf(i + 1)) / 2;
      ctx.fillStyle = 'rgba(227, 116, 0, 0.08)';
      ctx.fillRect(x0, padT, Math.max(1, x1 - x0), plotH);
    }
  }

  // Minimal horizontal gridlines (3 ticks)
  ctx.strokeStyle = '#e8eaed';
  ctx.lineWidth = 1;
  ctx.fillStyle = '#80868b';
  ctx.font = '11px -apple-system, BlinkMacSystemFont, sans-serif';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  const ticks = 4;
  for (let t = 0; t <= ticks; t++) {
    const val = (maxVal / ticks) * t;
    const y = yOf(val);
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(W - padR, y);
    ctx.stroke();
    ctx.fillText(val.toFixed(0) + 'ms', padL - 6, y);
  }

  // 33.3 ms real-time budget reference line
  if (33.33 <= maxVal) {
    const yb = yOf(33.33);
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = 'rgba(217, 48, 37, 0.55)';
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(padL, yb);
    ctx.lineTo(W - padR, yb);
    ctx.stroke();
    ctx.restore();
  }

  // Helper to paint min-max range ribbon + avg line
  function paintRange(minKey, avgKey, maxKey, bandFill, lineStroke, lineW) {
    ctx.beginPath();
    for (let i = 0; i < series.length; i++) {
      const x = xOf(i), y = yOf(series[i][maxKey]);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    for (let i = series.length - 1; i >= 0; i--) {
      ctx.lineTo(xOf(i), yOf(series[i][minKey]));
    }
    ctx.closePath();
    ctx.fillStyle = bandFill;
    ctx.fill();

    ctx.beginPath();
    for (let i = 0; i < series.length; i++) {
      const x = xOf(i), y = yOf(series[i][avgKey]);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = lineStroke;
    ctx.lineWidth = lineW;
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    ctx.stroke();
  }

  if (chartMode === 'both' || chartMode === 'tot') {
    paintRange('tot_min', 'tot_avg', 'tot_max', 'rgba(102, 157, 246, 0.16)', '#669df6', 1.7);
  }
  if (chartMode === 'both' || chartMode === 'inf') {
    paintRange('inf_min', 'inf_avg', 'inf_max', 'rgba(26, 115, 232, 0.24)', '#1a73e8', 2.2);
  }

  // Live endpoint dot + crisp live value tag
  const last = series[series.length - 1];
  const lx = xOf(series.length - 1);
  const liveVal = chartMode === 'tot' ? last.tot_avg : last.inf_avg;
  const ly = yOf(liveVal);
  ctx.beginPath();
  ctx.arc(lx, ly, 4, 0, Math.PI * 2);
  ctx.fillStyle = '#1a73e8';
  ctx.fill();
  ctx.beginPath();
  ctx.arc(lx, ly, 8, 0, Math.PI * 2);
  ctx.fillStyle = 'rgba(26, 115, 232, 0.18)';
  ctx.fill();

  // Live range summary at top-right of chart canvas
  ctx.fillStyle = '#5f6368';
  ctx.font = '11px -apple-system, BlinkMacSystemFont, sans-serif';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'top';
  ctx.fillText(
    `Inf ${last.inf_min.toFixed(1)}–${last.inf_max.toFixed(1)} ms · Tot ${last.tot_avg.toFixed(1)} ms · ${last.fps.toFixed(0)} fps`,
    W - padR,
    2
  );

  // Hover crosshair
  if (hoverIdx >= 0 && hoverIdx < series.length) {
    const hx = xOf(hoverIdx);
    ctx.strokeStyle = 'rgba(26, 115, 232, 0.35)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(hx, padT);
    ctx.lineTo(hx, padT + plotH);
    ctx.stroke();
  }

  // X-axis relative time labels
  ctx.fillStyle = '#80868b';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  const spanSec = Math.max(1, last.t - series[0].t);
  ctx.textAlign = 'left';
  ctx.fillText(`-${spanSec}s`, padL, H - 15);
  ctx.textAlign = 'center';
  ctx.fillText(`-${Math.round(spanSec / 2)}s`, padL + plotW / 2, H - 15);
  ctx.textAlign = 'right';
  ctx.fillText('now', W - padR, H - 15);

  ctx.restore();
}

window.addEventListener('resize', () => drawRangeChart(lastSeries));

function reschedule(ms) {
  if (ms !== currentInterval) {
    currentInterval = ms;
    clearInterval(pollTimer);
    pollTimer = setInterval(poll, currentInterval);
  }
}

async function poll() {
  if (pollInFlight) return;
  pollInFlight = true;
  const ac = new AbortController();
  const tid = setTimeout(() => ac.abort(), 1400);
  try {
    const r = await fetch('/api/status', { signal: ac.signal, cache: 'no-store' });
    clearTimeout(tid);
    if (!r.ok) throw new Error('HTTP ' + r.status);
    const s = await r.json();

    // Auto-heal MJPEG camera stream whenever USB reconnects OR coral-demo.service restarts!
    if (wasOffline || (lastSessionId && s.session_id && s.session_id !== lastSessionId)) {
      wasOffline = false;
      reloadStream();
    }
    if (s.session_id) lastSessionId = s.session_id;
    failStreak = 0;
    document.getElementById('lbl-conn').textContent = 'Connected';
    document.getElementById('dot-conn').className = 'dot green';

    // Header status strip
    const isNpu = s.backend === 'npu';
    document.getElementById('lbl-backend').textContent = isNpu ? 'Torq NPU' : 'Cortex-A55 CPU';
    document.getElementById('dot-backend').className = 'dot ' + (isNpu ? '' : 'amber');
    document.getElementById('btn-npu').className = isNpu ? 'active' : '';
    document.getElementById('btn-cpu').className = !isNpu ? 'active' : '';
    document.getElementById('btn-gesture').className = s.model === 'gesture' ? 'active' : '';
    document.getElementById('btn-mobilenet').className = s.model === 'mobilenet' ? 'active' : '';

    const pass = s.latency.within_budget;
    document.getElementById('lbl-budget').textContent = pass ? '33.3 ms pass' : '33.3 ms over';
    document.getElementById('dot-budget').className = 'dot ' + (pass ? 'green' : 'red');
    document.getElementById('lbl-fps').textContent = `${s.loop_fps.toFixed(1)} fps`;

    // Camera & Prediction
    document.getElementById('cam-fps').textContent = `CAM ${s.camera_fps.toFixed(1)} fps · NV12`;
    document.getElementById('pred-label').textContent = s.prediction.display_label;
    document.getElementById('pred-conf').textContent = (s.prediction.confidence * 100).toFixed(1) + '%';
    const lm = s.model === 'gesture' ? s.prediction.landmarks : null;
    const fCnt = lm && lm.fingers != null ? `${lm.fingers} fingers` : `valleys ${s.prediction.valleys || 0}`;
    document.getElementById('gate-info').textContent =
      `${s.prediction.detected ? 'Detected' : 'Idle'} · ${fCnt} · fg ${((s.prediction.fg_ratio || 0) * 100).toFixed(1)}% · solidity ${(s.prediction.solidity || 0).toFixed(2)}`;
    renderLandmarks(lm, !!s.prediction.detected);

    document.getElementById('probs').innerHTML = (s.prediction.top_k || []).slice(0, 4).map(([k, v]) => `
      <div class="prob-row">
        <div class="prob-name">${escHtml(k)}</div>
        <div class="prob-track"><div class="prob-fill" style="width:${Math.max(0, Math.min(100, v * 100)).toFixed(1)}%"></div></div>
        <div class="prob-val">${(v * 100).toFixed(1)}%</div>
      </div>`).join('');

    // Performance headline metrics & Range chart
    const L = s.latency;
    const activeBench = s.benchmarks && s.benchmarks[s.model];
    document.getElementById('model-spec-meta').textContent =
      isNpu ? s.model_spec.npu_vmfb : s.model_spec.cpu_vmfb;
    document.getElementById('m-inf').textContent = L.inference_ms.toFixed(2);
    document.getElementById('m-tot').textContent = L.total_ms.toFixed(1);
    document.getElementById('m-fps').textContent = s.loop_fps.toFixed(1);
    document.getElementById('m-speedup').textContent = activeBench ? activeBench.speedup.toFixed(1) : '--';

    lastSeries = s.timeseries || [];
    drawRangeChart(lastSeries);

    const scaleMax = Math.max(36.0, L.total_ms * 1.1);
    document.getElementById('seg-cap').style.width = (L.capture_ms / scaleMax * 100) + '%';
    document.getElementById('seg-pre').style.width = (L.preprocess_ms / scaleMax * 100) + '%';
    const segInf = document.getElementById('seg-inf');
    segInf.style.width = (L.inference_ms / scaleMax * 100) + '%';
    segInf.className = 'stage-seg stage-inf' + (pass ? '' : ' slow');
    document.getElementById('seg-post').style.width = (L.postprocess_ms / scaleMax * 100) + '%';
    document.getElementById('k-cap').textContent = L.capture_ms.toFixed(1) + 'ms';
    document.getElementById('k-pre').textContent = L.preprocess_ms.toFixed(1) + 'ms';
    document.getElementById('k-inf').textContent = L.inference_ms.toFixed(2) + 'ms';
    document.getElementById('k-post').textContent = L.postprocess_ms.toFixed(2) + 'ms';

    document.getElementById('bench-body').innerHTML = Object.entries(s.benchmarks || {}).map(([k, b]) => `
      <tr class="${k === s.model ? 'active-row' : ''}">
        <td>${escHtml(b.spec.name)}</td>
        <td class="num-blue">${b.npu_infer_ms.toFixed(2)} ms</td>
        <td class="num-muted">${b.cpu_infer_ms.toFixed(2)} ms</td>
        <td class="num-blue">${b.speedup.toFixed(1)}x</td>
        <td>${b.npu_total_ms <= 33.33 ? '<span class="tag-pass">PASS</span>' : '<span class="tag-over">OVER</span>'}</td>
      </tr>`).join('');

    // Live Gemma 3 270M Token Generation
    const llm = s.hat.llm || {};
    const st = llm.stream || {};
    const generating = !!llm.generating;
    reschedule(generating ? 90 : 260);

    const pulse = document.getElementById('llm-pulse');
    pulse.className = 'pulse-dot ' + (generating ? 'live' : (llm.ready ? 'ready' : ''));
    document.getElementById('llm-status-txt').textContent =
      generating ? `Streaming (${st.mode || 'llm'})` : (llm.ready ? 'Gemma 3 270M Ready' : 'Loading…');
    document.getElementById('llm-tok-cnt').textContent = st.token_count || 0;
    document.getElementById('llm-tok-s').textContent = st.tok_s ? `${st.tok_s.toFixed(1)} tok/s` : '-- tok/s';
    document.getElementById('llm-ttft').textContent = st.ttft_ms ? `${Math.round(st.ttft_ms)} ms` : '-- ms';
    document.getElementById('llm-elapsed').textContent =
      st.elapsed_ms ? `${(st.elapsed_ms / 1000).toFixed(2)} s · ${st.ts || ''}` : '';

    if (st.prompt) {
      document.getElementById('llm-prompt-echo').textContent = `Prompt · ${st.prompt}`;
    }

    const outEl = document.getElementById('llm-output');
    if (st.text || generating) {
      outEl.className = 'llm-output';
      outEl.innerHTML = escHtml(st.text || '') + (generating ? '<span class="caret"></span>' : '');
    } else {
      outEl.className = 'llm-output placeholder';
      outEl.textContent = 'Waiting for voice utterance or prompt…';
    }

    const tokens = st.tokens || [];
    document.getElementById('token-tape').innerHTML = tokens.slice(-28).map(tok =>
      `<span class="tok-chip">${escHtml(tok.replace(/\n/g, '↵').replace(/ /g, '·'))}</span>`
    ).join('');

    document.getElementById('btn-send').disabled = generating || !llm.ready;

    // Voice & Sensor HAT
    const v = s.hat.voice || {};
    const ph = v.phase || 'LOADING';
    document.getElementById('lbl-voice').textContent =
      ph === 'IDLE_KWS' ? 'Hey Coral Ready' : ph.replace(/_/g, ' ');
    document.getElementById('dot-voice').className =
      'dot ' + (ph === 'LISTENING_EPD' || ph === 'TRANSCRIBING' ? '' : (ph === 'IDLE_KWS' ? 'green' : 'amber'));

    if (v.last_text) {
      document.getElementById('voice-text').textContent = v.last_text;
      document.getElementById('voice-sub').textContent =
        `${v.last_intent || '-'} · STT ${v.last_infer_ms || 0}ms · LLM ${v.last_llm_ms || 0}ms · ${v.last_reason || ''}`;
    }

    const va = document.getElementById('voice-answer');
    const intent = v.last_intent || 'none';
    const sent = v.last_sentiment || 'none';
    if (intent === 'calc' || intent === 'count') {
      va.textContent = `${v.last_answer_text} (${v.last_beep_count}x)`;
      va.style.color = '#1a73e8';
    } else if (sent === 'positive') {
      va.textContent = 'POSITIVE';
      va.style.color = '#1e8e3e';
    } else if (sent === 'negative') {
      va.textContent = 'NEGATIVE';
      va.style.color = '#d93025';
    } else if (sent === 'neutral') {
      va.textContent = 'NEUTRAL';
      va.style.color = '#1a73e8';
    } else {
      va.textContent = ph === 'IDLE_KWS' ? 'LISTENING' : ph;
      va.style.color = '#5f6368';
    }

    document.getElementById('vu-l').style.width = dbToPct(v.left_dbfs ?? -80) + '%';
    document.getElementById('vu-r').style.width = dbToPct(v.right_dbfs ?? -80) + '%';
    document.getElementById('db-l').textContent = (v.left_dbfs ?? -80).toFixed(1) + ' dB';
    document.getElementById('db-r').textContent = (v.right_dbfs ?? -80).toFixed(1) + ' dB';

    const btn = s.hat.button || {};
    document.getElementById('voice-audit-meta').textContent =
      `Wakes ${v.wake_count ?? 0} · Button ${btn.short_presses ?? 0}/${btn.long_presses ?? 0}`;

    // LED Swatches
    const led = s.hat.led || {};
    document.getElementById('led-state-txt').textContent =
      `${(led.color || 'off').toUpperCase()}${led.manual_locked ? ' (manual)' : ''}`;
    document.getElementById('led-auto').className = led.manual_locked ? 'subtle' : 'active';
    document.querySelectorAll('.led-dot-btn').forEach(el => {
      el.classList.toggle('selected', el.dataset.c === led.color);
    });

    // Buzzer
    const buzz = s.hat.buzzer || {};
    const bm = document.getElementById('btn-mute');
    bm.textContent = buzz.muted ? 'Muted' : (buzz.sounding ? 'Beeping' : 'Audio ON');
    bm.className = buzz.muted ? 'danger-soft' : 'active';
    const bgb = document.getElementById('btn-gbeep');
    if (bgb) {
      bgb.textContent = buzz.gesture_beep ? 'Gesture Beep: ON' : 'Gesture Beep: OFF';
      bgb.className = buzz.gesture_beep ? 'active' : 'subtle';
    }
    document.getElementById('hat-foot').textContent =
      `MLT-9650 · ${buzz.beep_count || 0} beeps · last ${buzz.last_pattern || 'none'} · Board NPU LED ${led.npu_led ? 'ON' : 'OFF'}`;
  } catch (e) {
    clearTimeout(tid);
    failStreak += 1;
    if (failStreak >= 2) {
      wasOffline = true;
      document.getElementById('lbl-conn').textContent = 'Reconnecting…';
      document.getElementById('dot-conn').className = 'dot amber';
      reschedule(1000);
    }
  } finally {
    pollInFlight = false;
  }
}

pollTimer = setInterval(poll, currentInterval);
poll();
</script>
</body>
</html>
"""


class DashboardServer:
    """Embedded HTTP server serving the live dashboard, assets, MJPEG stream, and JSON API."""

    def __init__(
        self,
        host: str,
        port: int,
        get_status_fn: Callable[[], dict],
        get_jpeg_fn: Callable[[], Optional[bytes]],
        control_fn: Callable[[dict], dict],
        assets_dir: str = "/home/root/coral_demo/assets",
    ) -> None:
        self._host = host
        self._port = port
        self._get_status = get_status_fn
        self._get_jpeg = get_jpeg_fn
        self._control = control_fn
        self._assets_dir = assets_dir
        self._logo_bytes: Optional[bytes] = None
        logo_path = os.path.join(assets_dir, "coralboard.png")
        if os.path.isfile(logo_path):
            try:
                with open(logo_path, "rb") as f:
                    self._logo_bytes = f.read()
            except OSError:
                self._logo_bytes = None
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
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path.startswith("/assets/coralboard.png"):
                    data = parent._logo_bytes
                    if data is None:
                        self.send_error(HTTPStatus.NOT_FOUND)
                        return
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Cache-Control", "public, max-age=86400")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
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
