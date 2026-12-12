#!/usr/bin/env python3
"""Verify Sherpa-ONNX KWS + Silero VAD + SenseVoice-Small INT8 on Coralboard."""
import os
import time
import wave
import numpy as np
import sherpa_onnx

BASE = "/home/root/coral_demo/models/speech"

def get_rss_mb():
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024.0
    return 0.0

t0 = time.perf_counter()
kws = sherpa_onnx.KeywordSpotter(
    tokens=f"{BASE}/kws/tokens.txt",
    encoder=f"{BASE}/kws/encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx",
    decoder=f"{BASE}/kws/decoder-epoch-12-avg-2-chunk-16-left-64.onnx",
    joiner=f"{BASE}/kws/joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx",
    keywords_file=f"{BASE}/kws/keywords.txt",
    num_threads=1,
    provider="cpu",
)
print(f"KWS loaded in {(time.perf_counter()-t0)*1000:.0f}ms | RSS={get_rss_mb():.1f}MB")

t0 = time.perf_counter()
vad_cfg = sherpa_onnx.VadModelConfig()
vad_cfg.silero_vad.model = f"{BASE}/silero_vad.onnx"
vad_cfg.silero_vad.threshold = 0.45
vad_cfg.silero_vad.min_silence_duration = 0.75
vad_cfg.silero_vad.min_speech_duration = 0.25
vad_cfg.sample_rate = 16000
vad_cfg.num_threads = 1
vad = sherpa_onnx.VoiceActivityDetector(vad_cfg, buffer_size_in_seconds=15.0)
print(f"VAD loaded in {(time.perf_counter()-t0)*1000:.0f}ms | RSS={get_rss_mb():.1f}MB")

t0 = time.perf_counter()
sv = sherpa_onnx.OfflineRecognizer.from_sense_voice(
    model=f"{BASE}/sensevoice/model.int8.onnx",
    tokens=f"{BASE}/sensevoice/tokens.txt",
    num_threads=1,
    use_itn=True,
    language="auto",
    provider="cpu",
)
print(f"SenseVoice loaded in {(time.perf_counter()-t0)*1000:.0f}ms | RSS={get_rss_mb():.1f}MB")

for wav_name in ("ko.wav", "en.wav"):
    with wave.open(f"{BASE}/sensevoice/{wav_name}", "rb") as w:
        sr = w.getframerate()
        raw = w.readframes(w.getnframes())
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    t0 = time.perf_counter()
    stream = sv.create_stream()
    stream.accept_waveform(sr, samples)
    sv.decode_stream(stream)
    dt = (time.perf_counter() - t0) * 1000.0
    r = stream.result
    print(f"[{wav_name}] dur={len(samples)/sr:.2f}s infer={dt:.0f}ms | lang={r.lang} | emotion={r.emotion} | event={r.event} | text={r.text}")

print(f"FINAL RSS={get_rss_mb():.1f}MB")
