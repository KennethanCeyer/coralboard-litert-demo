#!/usr/bin/env python3
"""On-device Voice Sentiment Pipeline for Coralboard SL2619 Sensor HAT.

Flow:
1. HAT Dual PDM Microphones (ALSA hw:0,0, 16 kHz, S32_LE, stereo) -> DC-removed mono float32
2. Wake Word ('Hey Coral') via sherpa-onnx Zipformer KWS INT8 (always-on, no buzzer on random noise)
3. Wake Confirmation -> HAT MLT-9650 Buzzer beep + LED WHITE + 0.45s beep-echo guard
4. EPD (End-Point Detection) via Silero VAD (waits for speech start -> ~0.8s trailing silence)
5. Korean + English STT & Acoustic Emotion via SenseVoice-Small INT8 (num_threads=1)
6. Sentiment Fusion (Korean/English text lexicon with negation + SenseVoice emotion tag):
   - positive -> GREEN LED (5s) + positive chime
   - negative -> RED LED (5s) + negative chime
   - neutral  -> BLUE LED (5s) + neutral pip
"""

from __future__ import annotations

import math
import os
import re
import subprocess
import threading
import time
from typing import Callable, Optional, Tuple

import numpy as np
import sherpa_onnx

SAMPLE_RATE = 16000
CHUNK_SAMPLES = 512  # 32 ms @ 16 kHz (exact Silero VAD window size)

# Korean & English sentiment cues (checked with negation awareness)
_KO_POS_NEGATED = (
    "안 좋", "안좋", "좋지 않", "좋지않", "별로", "안 예", "예쁘지 않",
    "재미없", "재미 없", "안 기", "기쁘지 않", "행복하지 않", "만족스럽지",
    "안 훌륭", "안 멋", "안 신", "맘에 안", "마음에 안", "안 돼", "안돼",
)
_KO_NEG_NEGATED = (
    "안 나", "안나", "나쁘지 않", "나쁘지않", "안 싫", "싫지 않", "안 힘",
    "힘들지 않", "안 슬", "안 우울", "최악은 아니", "화나지 않", "짜증나지 않",
)

_KO_POSITIVE = (
    "좋아", "좋네", "좋다", "좋은", "좋았", "좋습니다", "좋아요", "최고", "행복",
    "감사", "고마워", "고맙", "멋져", "멋지", "멋있", "대박", "기뻐", "기쁘", "기쁨",
    "신나", "재밌", "재미있", "사랑", "완벽", "훌륭", "성공", "잘했", "잘하", "잘 되",
    "응원", "환영", "기대", "예뻐", "예쁘", "아름다", "즐거", "즐겁", "만족", "편안",
    "시원", "상쾌", "훌륭", "굿", "짱", "축하", "반가", "반갑", "다행", "든든", "최상",
    "괜찮아", "괜찮네", "괜찮다", "긍정", "맛있", "최애", "감동", "기분 좋",
)
_KO_NEGATIVE = (
    "싫어", "싫다", "싫네", "나빠", "나쁘", "나쁜", "최악", "짜증", "화나", "화가",
    "열받", "빡쳐", "힘들", "힘드", "우울", "슬퍼", "슬프", "아파", "아프", "피곤",
    "지쳐", "실망", "불만", "망했", "망하", "아쉽", "아쉬", "불편", "걱정", "불안",
    "무서", "두려", "괴로", "답답", "지루", "최저", "형편없", "엉망", "별로", "부정",
    "미워", "싫증", "스트레스", "속상", "억울", "서운", "화났", "맛없", "기분 나", "못하겠",
)

_EN_POS_NEGATED = (
    "not good", "not great", "not happy", "not nice", "not awesome", "not love",
    "not like", "don't like", "do not like", "didn't like", "not well", "no good",
    "not satisfied", "not fun", "not fine",
)
_EN_NEG_NEGATED = (
    "not bad", "not terrible", "not awful", "not sad", "not angry", "not hate",
    "not worst", "not disappointed", "not boring",
)
_EN_POSITIVE = (
    "good", "great", "awesome", "amazing", "wonderful", "excellent", "fantastic",
    "love", "loved", "happy", "glad", "thank", "thanks", "nice", "cool", "best",
    "perfect", "brilliant", "super", "enjoy", "fun", "beautiful", "positive",
    "congrats", "congratulations", "well done", "proud", "excited", "yay", "yes",
)
_EN_NEGATIVE = (
    "bad", "terrible", "awful", "horrible", "worst", "hate", "hated", "angry",
    "mad", "sad", "depressed", "tired", "upset", "annoyed", "annoying", "boring",
    "bored", "disappointed", "disappointing", "fail", "failed", "sucks", "stupid",
    "ugly", "pain", "hurt", "negative", "sorry", "unhappy", "stressed", "frustrated",
    "problem", "broken", "wrong", "never", "no way",
)


def classify_sentiment(text: str, emotion_tag: str) -> Tuple[str, str, float]:
    """Combines Korean/English text cues (with negation) and SenseVoice acoustic emotion.

    Returns (sentiment: 'positive'|'negative'|'neutral', reason, score).
    """
    clean = re.sub(r"\s+", " ", (text or "").strip())
    low = clean.lower()
    emo = (emotion_tag or "").upper()

    score = 0.0
    hits: list[str] = []

    # 1. Check negated expressions first (strong polarity flip)
    masked = low
    for pat in _KO_POS_NEGATED + _EN_POS_NEGATED:
        if pat in masked:
            score -= 2.0
            hits.append(f"-({pat})")
            masked = masked.replace(pat, " ")
    for pat in _KO_NEG_NEGATED + _EN_NEG_NEGATED:
        if pat in masked:
            score += 1.5
            hits.append(f"+({pat})")
            masked = masked.replace(pat, " ")

    # 2. Check Korean substrings
    for w in _KO_POSITIVE:
        if w in masked:
            score += 1.5
            hits.append(f"+{w}")
    for w in _KO_NEGATIVE:
        if w in masked:
            score -= 1.5
            hits.append(f"-{w}")

    # 3. Check English word-boundary matches
    for w in _EN_POSITIVE:
        if re.search(r"\b" + re.escape(w) + r"\b", masked):
            score += 1.5
            hits.append(f"+{w}")
    for w in _EN_NEGATIVE:
        if re.search(r"\b" + re.escape(w) + r"\b", masked):
            score -= 1.5
            hits.append(f"-{w}")

    # 4. Fuse SenseVoice acoustic emotion tag
    if "HAPPY" in emo:
        score += 1.2
        hits.append("emo:HAPPY")
    elif "ANGRY" in emo or "SAD" in emo:
        score -= 1.2
        hits.append(f"emo:{emo.strip('<|>')}")

    if score >= 0.8:
        return "positive", ", ".join(hits[:4]) or "positive", round(score, 2)
    if score <= -0.8:
        return "negative", ", ".join(hits[:4]) or "negative", round(score, 2)
    return "neutral", ", ".join(hits[:4]) or "neutral tone", round(score, 2)


class VoiceSentimentEngine:
    """Streams HAT Dual PDM Mic audio through KWS ('Hey Coral') -> EPD -> SenseVoice -> Sentiment."""

    def __init__(
        self,
        speech_dir: str = "/home/root/coral_demo/models/speech",
        device: str = "hw:0,0",
        on_wake: Optional[Callable[[str], None]] = None,
        on_epd_done: Optional[Callable[[float], None]] = None,
        on_result: Optional[Callable[[dict], None]] = None,
        on_idle: Optional[Callable[[], None]] = None,
        is_buzzer_active_fn: Optional[Callable[[], bool]] = None,
        analyzer_fn: Optional[Callable[[str, str], dict]] = None,
    ) -> None:
        self._speech_dir = speech_dir
        self._device = device
        self._on_wake = on_wake
        self._on_epd_done = on_epd_done
        self._on_result = on_result
        self._on_idle = on_idle
        self._is_buzzer_active = is_buzzer_active_fn
        self._analyzer_fn = analyzer_fn

        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None

        self._phase = "LOADING"  # LOADING | IDLE_KWS | WAKE_GUARD | LISTENING_EPD | TRANSCRIBING | RESULT_HOLD
        self._wake_guard_until = 0.0
        self._listen_start_ts = 0.0
        self._speech_started = False
        self._speech_start_ts = 0.0
        self._result_hold_until = 0.0
        self._manual_wake_requested = False

        self._audio_buf: list[np.ndarray] = []
        self._clean_buf: list[np.ndarray] = []
        self._decode_busy = False
        self._audit_path = "/home/root/coral_demo/voice_audit.jsonl"
        self._report_path = "/home/root/coral_demo/voice_30s_report.log"
        self._epd_timeouts = 0
        self._analytics = {
            "total_wakes": 0,
            "epd_ok": 0,
            "epd_timeouts": 0,
            "intents": {"calc": 0, "count": 0, "sentiment": 0},
            "avg_stt_ms": 0.0,
            "avg_llm_ms": 0.0,
            "avg_speech_peak_dbfs": -80.0,
            "last_report_ts": "",
        }
        self._stt_times: list[float] = []
        self._llm_times: list[float] = []
        self._speech_peaks: list[float] = []

        self._state = {
            "available": False,
            "models_ready": False,
            "phase": "LOADING",
            "wake_word": "Hey Coral",
            "wake_count": 0,
            "left_dbfs": -80.0,
            "right_dbfs": -80.0,
            "peak_dbfs": -80.0,
            "speech_detected": False,
            "last_text": "",
            "last_lang": "",
            "last_emotion": "",
            "last_intent": "none",  # calc | count | sentiment | none
            "last_answer_text": "",
            "last_numeric_answer": None,
            "last_beep_count": 0,
            "last_llm_ms": 0.0,
            "last_sentiment": "none",  # positive | negative | neutral | none
            "last_reason": "",
            "last_infer_ms": 0.0,
            "last_duration_s": 0.0,
            "last_speech_peak_dbfs": -80.0,
            "stt_lang_mode": "ko",
            "analytics": dict(self._analytics),
            "history": [],
        }

        self._kws = None
        self._kws_stream = None
        self._vad = None
        self._sv = None

        # Configure hardware DMIC DC filter & start ALSA capture BEFORE OV5647 camera starts
        # (prevents DHUB DMA contention between berlin_capture and camera-isp on SL2619).
        self._start_arecord()

        self._thread = threading.Thread(target=self._run_loop, name="hat-voice-ai", daemon=True)
        self._thread.start()
        self._reporter_thread = threading.Thread(target=self._report_30s_loop, name="voice-30s-audit", daemon=True)
        self._reporter_thread.start()

    def _report_30s_loop(self) -> None:
        """Writes a rolling 30-second voice accuracy & latency analysis report."""
        import json
        while not self._stop.wait(30.0):
            with self._lock:
                a = dict(self._analytics)
                a["intents"] = dict(self._analytics["intents"])
                hist = list(self._state["history"])[:3]
                ts = time.strftime("%H:%M:%S")
                self._analytics["last_report_ts"] = ts
                self._state["analytics"] = dict(self._analytics)
            total = a["epd_ok"] + a["epd_timeouts"]
            epd_rate = (a["epd_ok"] / total * 100.0) if total > 0 else 0.0
            recent_str = " | ".join(
                f"{h['intent']}:{h['text'][:18]}->{h['answer_text'][:16]}" for h in hist
            )
            line = (
                f"[VOICE-30S {ts}] wakes={a['total_wakes']} epd_ok={a['epd_ok']} "
                f"epd_timeout={a['epd_timeouts']} ({epd_rate:.0f}%) | "
                f"calc={a['intents']['calc']} count={a['intents']['count']} sent={a['intents']['sentiment']} | "
                f"avg_stt={a['avg_stt_ms']:.0f}ms avg_llm={a['avg_llm_ms']:.0f}ms "
                f"speech_peak={a['avg_speech_peak_dbfs']:.1f}dBFS"
                + (f" | recent=[{recent_str}]" if recent_str else "")
            )
            print(line, flush=True)
            try:
                with open(self._report_path, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
            except OSError:
                pass

    def _start_arecord(self) -> None:
        try:
            subprocess.run(
                ["amixer", "-c", "0", "cset", "numid=4", "1"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3,
            )
        except Exception:
            pass
        chunk_bytes = CHUNK_SAMPLES * 2 * 4  # stereo S32_LE
        cmd = [
            "arecord",
            "-D",
            self._device,
            "-f",
            "S32_LE",
            "-r",
            str(SAMPLE_RATE),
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
                bufsize=chunk_bytes * 4,
            )
            with self._lock:
                self._state["available"] = True
        except OSError as e:
            print(f"[VOICE] Failed to start arecord on {self._device}: {e}", flush=True)
            self._proc = None

    def _load_models(self) -> bool:
        try:
            t0 = time.perf_counter()
            kws_dir = os.path.join(self._speech_dir, "kws2025")
            sv_dir = os.path.join(self._speech_dir, "sensevoice")
            vad_path = os.path.join(self._speech_dir, "silero_vad.onnx")

            self._kws = sherpa_onnx.KeywordSpotter(
                tokens=os.path.join(kws_dir, "tokens.txt"),
                encoder=os.path.join(kws_dir, "encoder-epoch-13-avg-2-chunk-8-left-64.int8.onnx"),
                decoder=os.path.join(kws_dir, "decoder-epoch-13-avg-2-chunk-8-left-64.onnx"),
                joiner=os.path.join(kws_dir, "joiner-epoch-13-avg-2-chunk-8-left-64.int8.onnx"),
                keywords_file=os.path.join(kws_dir, "keywords.txt"),
                num_threads=1,
                provider="cpu",
            )
            self._kws_stream = self._kws.create_stream()

            vad_cfg = sherpa_onnx.VadModelConfig()
            vad_cfg.silero_vad.model = vad_path
            vad_cfg.silero_vad.threshold = 0.35
            vad_cfg.silero_vad.min_silence_duration = 0.80
            vad_cfg.silero_vad.min_speech_duration = 0.20
            vad_cfg.sample_rate = SAMPLE_RATE
            vad_cfg.num_threads = 1
            self._vad = sherpa_onnx.VoiceActivityDetector(vad_cfg, buffer_size_in_seconds=15.0)

            self._sv = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=os.path.join(sv_dir, "model.int8.onnx"),
                tokens=os.path.join(sv_dir, "tokens.txt"),
                num_threads=2,
                use_itn=True,
                language="ko",
                provider="cpu",
            )
            dt = (time.perf_counter() - t0) * 1000.0
            print(f"[VOICE] Loaded KWS ('Hey Coral') + Silero VAD + SenseVoice-Small INT8 (ko) in {dt:.0f} ms", flush=True)
            with self._lock:
                self._state["models_ready"] = True
                self._phase = "IDLE_KWS"
                self._state["phase"] = "IDLE_KWS"
            return True
        except Exception as e:
            print(f"[VOICE] Model load error: {e}", flush=True)
            with self._lock:
                self._phase = "ERROR"
                self._state["phase"] = f"ERROR: {e}"
            return False

    def trigger_wake(self, source: str = "manual") -> bool:
        with self._lock:
            if not self._state["models_ready"]:
                return False
            if self._phase in ("WAKE_GUARD", "LISTENING_EPD", "TRANSCRIBING"):
                return False
            self._manual_wake_requested = True
            return True

    def _enter_wake(self, label: str) -> None:
        now = time.monotonic()
        with self._lock:
            self._phase = "WAKE_GUARD"
            self._wake_guard_until = now + 0.48  # mask buzzer wake beep
            self._speech_started = False
            self._audio_buf.clear()
            self._clean_buf.clear()
            self._state["phase"] = "WAKE_GUARD"
            self._state["wake_count"] += 1
            self._analytics["total_wakes"] += 1
            self._state["analytics"] = dict(self._analytics)
            self._state["speech_detected"] = False
        if self._vad is not None:
            self._vad.reset()
        if self._kws is not None and self._kws_stream is not None:
            self._kws.reset_stream(self._kws_stream)
        print(f"[VOICE] Wake word triggered ({label}) -> Buzzer beep + starting EPD listening", flush=True)
        if self._on_wake is not None:
            try:
                self._on_wake(label)
            except Exception:
                pass

    def _finish_epd_and_decode(self, audio_clean: np.ndarray) -> None:
        import json
        dur_s = len(audio_clean) / float(SAMPLE_RATE)
        # Measure raw unclipped speech peak dBFS & apply linear AGC (zero tanh distortion!)
        raw_peak = float(np.max(np.abs(audio_clean)) + 1e-9)
        speech_peak_db = round(max(-80.0, 20.0 * math.log10(raw_peak)), 1)
        scale = min(35.0, 0.85 / raw_peak)
        samples_norm = np.clip(audio_clean * scale, -0.98, 0.98).astype(np.float32)

        with self._lock:
            self._phase = "TRANSCRIBING"
            self._state["phase"] = "TRANSCRIBING"
            self._state["speech_detected"] = False
            self._state["last_speech_peak_dbfs"] = speech_peak_db
            self._decode_busy = True

        if self._on_epd_done is not None:
            try:
                self._on_epd_done(dur_s)
            except Exception:
                pass

        def _worker(samples: np.ndarray, duration: float, peak_db: float) -> None:
            try:
                t0 = time.perf_counter()
                stream = self._sv.create_stream()
                stream.accept_waveform(SAMPLE_RATE, samples)
                self._sv.decode_stream(stream)
                infer_ms = (time.perf_counter() - t0) * 1000.0
                res = stream.result
                text = (res.text or "").strip()
                lang = (res.lang or "").strip("<|>")
                emotion = (res.emotion or "").strip("<|>")

                if self._analyzer_fn is not None:
                    analysis = self._analyzer_fn(text, emotion)
                else:
                    sent, reason, score = classify_sentiment(text, emotion)
                    cmap = {"positive": "green", "negative": "red", "neutral": "blue"}
                    analysis = {
                        "intent": "sentiment",
                        "numeric_answer": None,
                        "beep_count": 0,
                        "answer_text": sent.upper(),
                        "led_color": cmap[sent],
                        "sentiment": sent,
                        "reason": reason,
                        "llm_ms": 0.0,
                        "llm_raw": "",
                    }

                intent = analysis.get("intent", "sentiment")
                beep_n = int(analysis.get("beep_count", 0) or 0)
                hold_sec = 5.0 if intent == "sentiment" else max(5.0, beep_n * 0.28 + 3.0)

                entry = {
                    "text": text if text else "(no speech recognized)",
                    "lang": lang,
                    "emotion": emotion,
                    "intent": intent,
                    "answer_text": analysis.get("answer_text", ""),
                    "numeric_answer": analysis.get("numeric_answer"),
                    "beep_count": beep_n,
                    "led_color": analysis.get("led_color", "blue"),
                    "sentiment": analysis.get("sentiment", "none"),
                    "reason": analysis.get("reason", ""),
                    "llm_ms": analysis.get("llm_ms", 0.0),
                    "llm_raw": analysis.get("llm_raw", ""),
                    "infer_ms": round(infer_ms, 0),
                    "duration_s": round(duration, 2),
                    "speech_peak_dbfs": peak_db,
                    "ts": time.strftime("%H:%M:%S"),
                }
                print(
                    f"[VOICE] EPD={duration:.2f}s (peak={peak_db:.1f}dB) | STT={infer_ms:.0f}ms | "
                    f"LLM={entry['llm_ms']:.0f}ms | intent={intent.upper()} -> {entry['answer_text']} "
                    f"(beeps={beep_n}, LED={entry['led_color']}) | text={text} | raw_llm={entry['llm_raw']}",
                    flush=True,
                )
                try:
                    with open(self._audit_path, "a", encoding="utf-8") as af:
                        af.write(json.dumps(entry, ensure_ascii=False) + "\n")
                except OSError:
                    pass

                with self._lock:
                    self._phase = "RESULT_HOLD"
                    self._result_hold_until = time.monotonic() + hold_sec
                    self._state["phase"] = "RESULT_HOLD"
                    self._state["last_text"] = entry["text"]
                    self._state["last_lang"] = lang
                    self._state["last_emotion"] = emotion
                    self._state["last_intent"] = intent
                    self._state["last_answer_text"] = entry["answer_text"]
                    self._state["last_numeric_answer"] = entry["numeric_answer"]
                    self._state["last_beep_count"] = beep_n
                    self._state["last_llm_ms"] = entry["llm_ms"]
                    self._state["last_sentiment"] = entry["sentiment"]
                    self._state["last_reason"] = entry["reason"]
                    self._state["last_infer_ms"] = round(infer_ms, 0)
                if self._kws is not None and self._kws_stream is not None:
                    try:
                        self._kws.reset_stream(self._kws_stream)
                    except Exception:
                        pass
                    self._state["last_duration_s"] = round(duration, 2)
                    self._analytics["epd_ok"] += 1
                    if intent in self._analytics["intents"]:
                        self._analytics["intents"][intent] += 1
                    self._stt_times.append(infer_ms)
                    self._llm_times.append(float(entry["llm_ms"]))
                    self._speech_peaks.append(peak_db)
                    self._analytics["avg_stt_ms"] = round(float(np.mean(self._stt_times[-20:])), 0)
                    self._analytics["avg_llm_ms"] = round(float(np.mean(self._llm_times[-20:])), 0)
                    self._analytics["avg_speech_peak_dbfs"] = round(float(np.mean(self._speech_peaks[-20:])), 1)
                    self._state["analytics"] = dict(self._analytics)
                    hist = list(self._state["history"])
                    hist.insert(0, entry)
                    self._state["history"] = hist[:6]
                    self._decode_busy = False

                if self._on_result is not None:
                    try:
                        self._on_result(entry)
                    except Exception:
                        pass
            except Exception as e:
                print(f"[VOICE] Decode error: {e}", flush=True)
                with self._lock:
                    self._phase = "IDLE_KWS"
                    self._state["phase"] = "IDLE_KWS"
                    self._decode_busy = False
                if self._on_idle is not None:
                    self._on_idle()

        threading.Thread(
            target=_worker, args=(samples_norm, dur_s, speech_peak_db), name="sensevoice-decode", daemon=True
        ).start()

    def _run_loop(self) -> None:
        # Load speech models on a helper thread while immediately draining arecord so ALSA never overruns
        loader_thread = threading.Thread(target=self._load_models, name="voice-loader", daemon=True)
        loader_thread.start()

        chunk_bytes = CHUNK_SAMPLES * 2 * 4  # stereo S32_LE
        if self._proc is None:
            self._start_arecord()
        if self._proc is None:
            return

        full_scale = float(2**31)
        dc_l = 0.0
        dc_r = 0.0
        dc_init = False
        gain = 12.0

        while not self._stop.is_set() and self._proc and self._proc.stdout:
            raw = self._proc.stdout.read(chunk_bytes)
            if not raw or len(raw) < chunk_bytes:
                break

            stereo = np.frombuffer(raw, dtype="<i4").reshape(-1, 2).astype(np.float32) / full_scale
            # Smooth per-channel DC offset removal for PDM microphones
            m_l = float(stereo[:, 0].mean())
            m_r = float(stereo[:, 1].mean())
            if not dc_init:
                dc_l, dc_r, dc_init = m_l, m_r, True
            else:
                dc_l = 0.92 * dc_l + 0.08 * m_l
                dc_r = 0.92 * dc_r + 0.08 * m_r

            ch_l = stereo[:, 0] - dc_l
            ch_r = stereo[:, 1] - dc_r
            rms_l = float(np.sqrt(np.mean(ch_l * ch_l)) + 1e-9)
            rms_r = float(np.sqrt(np.mean(ch_r * ch_r)) + 1e-9)
            peak = float(max(np.max(np.abs(ch_l)), np.max(np.abs(ch_r))) + 1e-9)

            db_l = max(-80.0, 20.0 * math.log10(rms_l))
            db_r = max(-80.0, 20.0 * math.log10(rms_r))
            db_peak = max(-80.0, 20.0 * math.log10(peak))

            # Two clean paths: linear unclipped mono for STT, soft-boosted mono for KWS/VAD
            mono_clean = (0.5 * (ch_l + ch_r)).astype(np.float32)
            mono = np.tanh(mono_clean * gain).astype(np.float32)

            now = time.monotonic()
            with self._lock:
                self._state["left_dbfs"] = round(db_l, 1)
                self._state["right_dbfs"] = round(db_r, 1)
                self._state["peak_dbfs"] = round(db_peak, 1)
                phase = self._phase
                models_ready = self._state["models_ready"]
                manual_req = self._manual_wake_requested
                if manual_req:
                    self._manual_wake_requested = False

            if not models_ready:
                continue

            if manual_req:
                self._enter_wake("DASHBOARD_TRIGGER")
                continue

            if phase == "RESULT_HOLD":
                if now >= self._result_hold_until:
                    with self._lock:
                        self._phase = "IDLE_KWS"
                        self._state["phase"] = "IDLE_KWS"
                    if self._on_idle is not None:
                        try:
                            self._on_idle()
                        except Exception:
                            pass
                    phase = "IDLE_KWS"
                # Keep listening for 'Hey Coral' barge-in even while sentiment/result LED is still showing!

            if phase == "TRANSCRIBING":
                continue

            if phase == "WAKE_GUARD":
                if now >= self._wake_guard_until:
                    with self._lock:
                        self._phase = "LISTENING_EPD"
                        self._listen_start_ts = now
                        self._state["phase"] = "LISTENING_EPD"
                continue

            if phase in ("IDLE_KWS", "RESULT_HOLD"):
                # Ignore self-produced buzzer beeps (e.g. from count beeps or gesture detections)
                if self._is_buzzer_active and self._is_buzzer_active():
                    continue
                try:
                    self._kws_stream.accept_waveform(SAMPLE_RATE, mono)
                    while self._kws.is_ready(self._kws_stream):
                        self._kws.decode_stream(self._kws_stream)
                    kw = self._kws.get_result(self._kws_stream)
                    if kw:
                        self._enter_wake(kw)
                except Exception as e:
                    print(f"[VOICE] KWS step error (resetting stream): {e}", flush=True)
                    self._kws_stream = self._kws.create_stream()
                continue

            if phase == "LISTENING_EPD":
                self._vad.accept_waveform(mono)
                is_speech = bool(self._vad.is_speech_detected())
                if is_speech and not self._speech_started:
                    self._speech_started = True
                    self._speech_start_ts = now
                if self._speech_started:
                    self._clean_buf.append(mono_clean)
                else:
                    # Keep 250ms pre-roll of clean audio so the first syllable is never clipped!
                    self._clean_buf.append(mono_clean)
                    if len(self._clean_buf) > 8:
                        self._clean_buf.pop(0)

                with self._lock:
                    self._state["speech_detected"] = is_speech

                # Case 1: Silero VAD finished a complete speech segment (EPD complete!)
                if not self._vad.empty():
                    self._vad.pop()
                    seg_clean = np.concatenate(self._clean_buf) if self._clean_buf else mono_clean
                    if len(seg_clean) >= int(0.25 * SAMPLE_RATE):
                        self._finish_epd_and_decode(seg_clean)
                        continue

                # Case 2: Max utterance cap (7.0 s after speech started)
                if self._speech_started and (now - self._speech_start_ts) >= 7.0:
                    self._vad.flush()
                    while not self._vad.empty():
                        self._vad.pop()
                    seg_clean = np.concatenate(self._clean_buf) if self._clean_buf else mono_clean
                    self._finish_epd_and_decode(seg_clean)
                    continue

                # Case 3: No speech timeout (5.0 s silence after 'Hey Coral')
                if not self._speech_started and (now - self._listen_start_ts) >= 5.0:
                    print("[VOICE] No speech detected after wake word -> returning to IDLE", flush=True)
                    with self._lock:
                        self._phase = "IDLE_KWS"
                        self._state["phase"] = "IDLE_KWS"
                        self._state["speech_detected"] = False
                        self._analytics["epd_timeouts"] += 1
                        self._state["analytics"] = dict(self._analytics)
                    if self._on_idle is not None:
                        try:
                            self._on_idle()
                        except Exception:
                            pass

        with self._lock:
            self._state["available"] = False

    def is_owning_led(self) -> bool:
        with self._lock:
            return self._phase in ("WAKE_GUARD", "LISTENING_EPD", "TRANSCRIBING", "RESULT_HOLD")

    def is_transcribing(self) -> bool:
        with self._lock:
            return self._phase == "TRANSCRIBING"

    def simulate_text(self, text: str, emotion: str = "NEUTRAL") -> dict:
        """Runs the exact post-EPD LLM analysis + HAT LED/buzzer callback on a text string."""
        if self._analyzer_fn is not None:
            analysis = self._analyzer_fn(text, emotion)
        else:
            sent, reason, _ = classify_sentiment(text, emotion)
            cmap = {"positive": "green", "negative": "red", "neutral": "blue"}
            analysis = {
                "intent": "sentiment",
                "numeric_answer": None,
                "beep_count": 0,
                "answer_text": sent.upper(),
                "led_color": cmap[sent],
                "sentiment": sent,
                "reason": reason,
                "llm_ms": 0.0,
            }
        intent = analysis.get("intent", "sentiment")
        beep_n = int(analysis.get("beep_count", 0) or 0)
        hold_sec = 5.0 if intent == "sentiment" else max(5.0, beep_n * 0.28 + 3.0)
        entry = {
            "text": text,
            "lang": "ko",
            "emotion": emotion,
            "intent": intent,
            "answer_text": analysis.get("answer_text", ""),
            "numeric_answer": analysis.get("numeric_answer"),
            "beep_count": beep_n,
            "led_color": analysis.get("led_color", "blue"),
            "sentiment": analysis.get("sentiment", "none"),
            "reason": analysis.get("reason", ""),
            "llm_ms": analysis.get("llm_ms", 0.0),
            "infer_ms": 0.0,
            "duration_s": 0.0,
            "ts": time.strftime("%H:%M:%S"),
        }
        with self._lock:
            self._phase = "RESULT_HOLD"
            self._result_hold_until = time.monotonic() + hold_sec
            self._state["phase"] = "RESULT_HOLD"
            self._state["last_text"] = entry["text"]
            self._state["last_lang"] = "ko"
            self._state["last_emotion"] = emotion
            self._state["last_intent"] = intent
            self._state["last_answer_text"] = entry["answer_text"]
            self._state["last_numeric_answer"] = entry["numeric_answer"]
            self._state["last_beep_count"] = beep_n
            self._state["last_llm_ms"] = entry["llm_ms"]
            self._state["last_sentiment"] = entry["sentiment"]
            self._state["last_reason"] = entry["reason"]
            hist = list(self._state["history"])
            hist.insert(0, entry)
            self._state["history"] = hist[:6]
        if self._on_result is not None:
            self._on_result(entry)
        return entry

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
