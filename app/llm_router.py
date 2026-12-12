#!/usr/bin/env python3
"""On-device Edge LLM (Gemma-3-270M-it-QAT Q4_0 via llama.cpp) Intent & Tool Router.

Handles three capabilities seamlessly from Korean & English speech:
1. Math calculation ('2+3은 몇이야?', '6*2는 몇이야?', '이 더하기 삼은?') -> exact answer + N buzzer beeps
2. Word counting ('내가 방금 문장에서 딸기를 몇번 말했어?') -> exact count in prev/curr utterance + N buzzer beeps
3. Sentiment analysis ('오늘 기분 너무 좋았어') -> positive(Green) / negative(Red) / neutral(Blue)
"""

from __future__ import annotations

import ast
import json
import operator
import os
import re
import subprocess
import threading
import time
import urllib.request
from typing import Optional, Tuple

from voice_pipeline import classify_sentiment

SENT_GRAMMAR = 'root ::= "positive" | "negative" | "neutral"'
MATH_GRAMMAR = r'root ::= [0-9]+ ("+" | "-" | "*" | "/" | "**") [0-9]+'

SENT_PROMPT_TPL = (
    "Classify the sentiment of the Korean/English sentence as exactly one word: "
    "positive, negative, or neutral.\n"
    "Use neutral for plain facts, schedules, dates, or statements without emotion.\n"
    "Sentence: {text}\n"
    "Sentiment:"
)

MATH_PROMPT_TPL = (
    "Extract the arithmetic expression from the Korean question using only digits and one operator.\n"
    "Question: {text}\n"
    "Expression:"
)

_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def safe_eval_math(expr: str) -> Optional[float]:
    """Safely evaluate basic arithmetic & bounded exponentiation via Python AST."""
    if not expr:
        return None
    cleaned = (
        expr.replace("×", "*")
        .replace("x", "*")
        .replace("X", "*")
        .replace("÷", "/")
        .replace("−", "-")
        .replace("^", "**")
        .strip()
    )
    if not re.fullmatch(r"[0-9+\-*/().\s]+", cleaned):
        return None
    try:
        node = ast.parse(cleaned, mode="eval").body
    except SyntaxError:
        return None

    def _eval(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.UnaryOp) and type(n.op) in _SAFE_OPS:
            return _SAFE_OPS[type(n.op)](_eval(n.operand))
        if isinstance(n, ast.BinOp) and type(n.op) in _SAFE_OPS:
            left = _eval(n.left)
            right = _eval(n.right)
            if isinstance(n.op, (ast.Div, ast.FloorDiv, ast.Mod)) and abs(right) < 1e-12:
                raise ZeroDivisionError()
            if isinstance(n.op, ast.Pow):
                if abs(left) > 1000 or abs(right) > 20 or (left < 0 and abs(right - round(right)) > 1e-6):
                    raise ValueError("Exponent out of safe bounds")
            return _SAFE_OPS[type(n.op)](left, right)
        raise ValueError("Unsupported AST node")

    try:
        val = _eval(node)
        if not (-1e9 < val < 1e9):
            return None
        return val
    except Exception:
        return None


_KO_NUM_MAP = {
    "영": "0", "공": "0",
    "일": "1", "하나": "1", "한": "1", "이름": "1", "이른": "1", "일은": "1", "일이": "1",
    "이": "2", "둘": "2", "두": "2", "이는": "2", "이는는": "2", "이가": "2",
    "삼": "3", "셋": "3", "세": "3", "삼은": "3", "삼이": "3",
    "사": "4", "넷": "4", "네": "4", "사는": "4", "사가": "4",
    "오": "5", "다섯": "5", "오는": "5", "오가": "5",
    "육": "6", "여섯": "6", "육은": "6", "육이": "6",
    "칠": "7", "일곱": "7", "칠은": "7", "칠이": "7",
    "팔": "8", "여덟": "8", "팔은": "8", "팔이": "8",
    "구": "9", "아홉": "9", "구는": "9", "구가": "9",
    "십": "10", "열": "10", "십은": "10", "열은": "10",
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
}

_KO_OP_PATTERNS = [
    (r"더\s*하기|도\s*하기|다\s*하기|더\s*기|도\s*기|다\s*기|과\s*아기|더\s*아기|플러스|프러스|plus|\+", "+"),
    (r"빼\s*기|배\s*기|페\s*기|마이너스|minus|-", "-"),
    (r"곱\s*하기|고파\s*하기|고파\s*기|고\s*하기|곱\s*기|과\s*하기|곱하|곱|times|×|\*", "*"),
    (r"나누\s*기|나느\s*기|나노\s*기|나\s*기|divided\s*by|÷|/", "/"),
]


_KO_DIGIT_VAL = {
    "영": 0, "공": 0,
    "일": 1, "이": 2, "삼": 3, "사": 4, "오": 5,
    "육": 6, "유": 6, "용": 6, "칠": 7, "팔": 8, "구": 9,
}


def _parse_ko_compound_num(word: str) -> Optional[str]:
    """Parse Korean Sino-Korean compound numbers like 십육 -> 16, 이십사 -> 24."""
    w = word.strip()
    if not w or "십" not in w:
        return None
    parts = w.split("십")
    if len(parts) != 2:
        return None
    tens_s, ones_s = parts[0], parts[1]
    if tens_s == "":
        tens = 1
    elif tens_s in _KO_DIGIT_VAL:
        tens = _KO_DIGIT_VAL[tens_s]
    else:
        return None
    if ones_s == "":
        ones = 0
    elif ones_s in _KO_DIGIT_VAL:
        ones = _KO_DIGIT_VAL[ones_s]
    else:
        return None
    return str(tens * 10 + ones)


def _tok_to_num(tok: str) -> Optional[str]:
    """Convert a single Arabic or Korean number token (with optional particles) to numeric string."""
    low = tok.lower().strip()
    if not low:
        return None
    if low.isdigit():
        return low
    if low in _KO_NUM_MAP:
        return _KO_NUM_MAP[low]
    stem = re.sub(r"(?:의|에|은|는|이|가|을|를|에서|랑|이랑|야|이야|이지|지|분)+$", "", low)
    comp = _parse_ko_compound_num(stem)
    if comp is not None:
        return comp
    if stem in _KO_NUM_MAP:
        return _KO_NUM_MAP[stem]
    return None


def _extract_power_or_sqrt(s: str) -> Optional[Tuple[str, float]]:
    """Parse Korean/English powers ('2의 3제곱은?', '이에 삼제곱분', '3의 제곱', '2의 4승') and sqrt ('루트 16')."""
    # Normalize spaced Sino-Korean compound numbers first
    t = re.sub(r"([이삼사오육칠팔구])\s+십", r"\1십", s)
    t = re.sub(r"십\s+([일이삼사오육칠팔구유용])", r"십\1", t)

    # Square root: "루트 16", "루트 구", "16의 제곱근"
    m_sqrt = re.search(r"(?:루트|sqrt)\s*([0-9]+|[가-힣]+)", t, re.IGNORECASE)
    if m_sqrt:
        num = _tok_to_num(m_sqrt.group(1))
        if num is not None:
            val = safe_eval_math(f"{num}**0.5")
            if val is not None:
                return f"sqrt({num})", val
    m_sqrt2 = re.search(r"([0-9]+|[가-힣]+?)(?:의|에)?\s*제곱근", t)
    if m_sqrt2:
        num = _tok_to_num(m_sqrt2.group(1))
        if num is not None:
            val = safe_eval_math(f"{num}**0.5")
            if val is not None:
                return f"sqrt({num})", val

    # Powers with explicit exponent: "2의 3제곱", "이에 삼제곱분", "2의 세제곱", "2의 4승"
    m_pow = re.search(
        r"([0-9]+|[가-힣]+?)\s*(?:의|에)?\s*([0-9]+|[가-힣]+?)?\s*(?:제\s*곱|승)(?:은|는|이|가|분|이야|이지|야)?",
        t,
    )
    if m_pow and any(k in t for k in ("제곱", "제 곱", "승")):
        base_raw = (m_pow.group(1) or "").strip()
        exp_raw = (m_pow.group(2) or "").strip()
        # Handle glued "삼제곱" where base is before space and exp is attached to 제곱
        base_num = _tok_to_num(base_raw)
        if base_num is None and len(base_raw) >= 2:
            # e.g., "혹시이에" -> tail "이에" -> "2"
            for cut in range(1, len(base_raw)):
                cand = _tok_to_num(base_raw[cut:])
                if cand is not None:
                    base_num = cand
                    break
        if base_num is not None:
            if exp_raw:
                exp_num = _tok_to_num(exp_raw)
                # Handle "세제곱" / "네제곱" / "두제곱" -> 3 / 4 / 2
                if exp_num is None:
                    exp_num = _tok_to_num(re.sub(r"^(?:의|에)", "", exp_raw))
            else:
                exp_num = "2"  # "3의 제곱" -> 3^2
            if exp_num is not None:
                expr = f"{base_num}**{exp_num}"
                val = safe_eval_math(expr)
                if val is not None:
                    return expr, val
    return None


def _extract_math_fallback(text: str) -> Optional[Tuple[str, float]]:
    """Deterministic parser for Korean/English spoken arithmetic (handles powers, sqrt, STT homophones, decimals)."""
    # Strip sentence-ending punctuation first so trailing '.' never attaches to a number
    s = re.sub(r"[?!.,。]+$", "", text.strip()).strip()
    pw = _extract_power_or_sqrt(s)
    if pw is not None:
        return pw
    s_norm = s.replace("×", "*").replace("÷", "/")
    # Merge spaced Sino-Korean compound numbers: "십 육" -> "십육", "이 십 사" -> "이십사"
    s_norm = re.sub(r"([이삼사오육칠팔구])\s+십", r"\1십", s_norm)
    s_norm = re.sub(r"십\s+([일이삼사오육칠팔구])(?=\s|$|은|는|이|가|을|를|더|도|다|빼|곱|고|나누|\+|-|\*|/)", r"십\1", s_norm)
    for pat, sym in _KO_OP_PATTERNS:
        s_norm = re.sub(pat, f" {sym} ", s_norm, flags=re.IGNORECASE)
    # Normalize Korean spoken decimal "점" -> " . "
    s_norm = re.sub(r"점", " . ", s_norm)
    if any(op in s_norm for op in ("+", "-", "*", "/")):
        tokens = re.findall(r"[0-9]+|[가-힣A-Za-z]+|[+\-*/().]", s_norm)
        expr_parts: list[str] = []
        for idx, tok in enumerate(tokens):
            low = tok.lower()
            if tok in ("+", "-", "*", "/", "(", ")", ".") or tok.isdigit():
                expr_parts.append(tok)
            elif low in _KO_NUM_MAP:
                expr_parts.append(_KO_NUM_MAP[low])
            else:
                stem = re.sub(r"(?:은|는|이|가|을|를|에|에서|랑|이랑|야|이야|이지|지)+$", "", low)
                comp = _parse_ko_compound_num(stem)
                if comp is not None:
                    expr_parts.append(comp)
                elif stem in _KO_NUM_MAP:
                    expr_parts.append(_KO_NUM_MAP[stem])
                elif len(stem) >= 2 and stem[-1] in _KO_NUM_MAP:
                    # Handle glued prefix before operator like "혹시사" -> "4" right before "+"
                    nxt_is_op = (idx + 1 < len(tokens) and tokens[idx + 1] in ("+", "-", "*", "/", "."))
                    if nxt_is_op:
                        expr_parts.append(_KO_NUM_MAP[stem[-1]])
        expr = "".join(expr_parts)
        # Drop stray non-decimal dots (e.g., trailing '.' after digits)
        expr = re.sub(r"(?<!\d)\.(?!\d)|(?<=\d)\.(?!\d)|(?<!\d)\.(?=\d)", "", expr)
        if any(op in expr for op in ("+", "-", "*", "/")):
            val = safe_eval_math(expr)
            if val is not None:
                return expr, val
    return None


def _extract_count_fallback(text: str) -> Optional[Tuple[str, str]]:
    """Deterministic extractor for Korean/English word-counting questions."""
    s = text.strip()
    # Do NOT treat arithmetic questions as word counting!
    if _extract_math_fallback(s) is not None:
        return None
    # Korean: "딸기를 몇 번 말했어", "딸기 몇번 나왔어", "사과가 몇 개야"
    m = re.search(
        r"([가-힣A-Za-z0-9]+?)(?:을|를|이|가|은|는)?\s*(?:몇\s*번|몇번|몇\s*개|몇개|몇\s*회|몇회)",
        s,
    )
    if m:
        target = m.group(1).strip()
        if target and target not in ("문장", "문장에서", "방금", "아까", "내가", "여기서", "말", "혹시"):
            scope = "prev" if any(k in s for k in ("방금", "아까", "이전", "앞", "전")) else "curr"
            return target, scope
    # English: "how many times did I say strawberry"
    m_en = re.search(r"how many times .*?\bsay\s+([A-Za-z0-9]+)", s, re.IGNORECASE)
    if m_en:
        target = m_en.group(1).strip()
        scope = "prev" if any(k in s.lower() for k in ("previous", "last", "just", "before")) else "curr"
        return target, scope
    return None


def _count_target_accurately(target: str, scope: str, prev_text: str, curr_text: str) -> Tuple[int, str]:
    """Counts exact occurrences of target without double-counting the question clause."""
    target_clean = re.sub(r"(을|를|이|가|은|는)$", "", (target or "").strip())
    if not target_clean:
        return 0, ""

    def _strip_question_tail(txt: str) -> str:
        # Remove the trailing question part "...딸기를 몇 번 말했어?" so target in the question isn't counted
        idx = re.search(r"(?:몇\s*번|몇번|몇\s*개|몇개|how many times)", txt, re.IGNORECASE)
        if idx:
            prefix = txt[: idx.start()]
            # Also trim the final mention of target right before "몇 번"
            prefix = re.sub(
                re.escape(target_clean) + r"(?:을|를|이|가|은|는)?\s*$",
                "",
                prefix.strip(),
                flags=re.IGNORECASE,
            )
            return prefix.strip()
        return txt

    use_prev = (scope == "prev" and bool(prev_text.strip()))
    if use_prev:
        haystack = prev_text
        used_scope = "prev"
    else:
        haystack = _strip_question_tail(curr_text)
        used_scope = "curr"
        # If current sentence has nothing before the question and prev_text exists, count in prev_text!
        if len(haystack) < len(target_clean) and prev_text.strip():
            haystack = prev_text
            used_scope = "prev"

    count = len(re.findall(re.escape(target_clean), haystack, flags=re.IGNORECASE))
    return count, used_scope


class EdgeLLMRouter:
    """Manages local Gemma-3-270M-it-QAT (or GGUF) llama-server and routes voice utterances."""

    def __init__(
        self,
        llama_dir: str = "/home/root/coral_demo/llama",
        model_path: str = "/home/root/coral_demo/models/llm/gemma-3-270m-it-qat-Q4_0.gguf",
        port: int = 8091,
    ) -> None:
        self._llama_dir = llama_dir
        self._model_path = model_path
        self._port = port
        self._base_url = f"http://127.0.0.1:{port}"
        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        self._call_lock = threading.Lock()
        self._ready = False
        self._model_name = os.path.basename(model_path)
        self._last_statement = ""
        self._last_llm_ms = 0.0
        self._last_raw_json = ""

        # Live token streaming telemetry for dashboard
        self._generating = False
        self._stream_seq = 0
        self._stream_mode = "idle"  # idle | sentiment | math | playground
        self._stream_prompt = ""
        self._stream_text = ""
        self._stream_tokens: list[str] = []
        self._stream_token_count = 0
        self._stream_ttft_ms = 0.0
        self._stream_tok_s = 0.0
        self._stream_elapsed_ms = 0.0
        self._stream_done = True
        self._stream_ts = ""
        self._stream_history: list[dict] = []

        self._thread = threading.Thread(target=self._bootstrap, name="edge-llm-boot", daemon=True)
        self._thread.start()

    def _is_healthy(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self._base_url}/health", timeout=1.5) as r:
                return r.status == 200
        except Exception:
            return False

    def is_generating(self) -> bool:
        with self._lock:
            return self._generating

    def _bootstrap(self) -> None:
        # Reuse existing llama-server if already listening on 8091, otherwise launch it
        if not self._is_healthy():
            bin_path = os.path.join(self._llama_dir, "llama-server")
            if not (os.path.exists(bin_path) and os.path.exists(self._model_path)):
                print("[LLM] llama-server or GGUF model missing; using fallback parser only", flush=True)
                return
            env = os.environ.copy()
            env["LD_LIBRARY_PATH"] = self._llama_dir + ":" + env.get("LD_LIBRARY_PATH", "")
            cmd = [
                bin_path,
                "-m",
                self._model_path,
                "--host",
                "127.0.0.1",
                "--port",
                str(self._port),
                "-t",
                "2",
                "-c",
                "384",
                "-np",
                "1",
                "--no-webui",
            ]
            log_f = open("/home/root/coral_demo/llama.log", "w", encoding="utf-8")
            self._proc = subprocess.Popen(
                cmd,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                env=env,
            )
            for _ in range(30):
                if self._is_healthy():
                    break
                time.sleep(0.5)

        if not self._is_healthy():
            print("[LLM] llama-server failed to become healthy", flush=True)
            return

        # Pre-warm Gemma 3 270M KV cache with 1-word sentiment grammar (~1.0s)
        try:
            t0 = time.perf_counter()
            self._call_llm(
                SENT_PROMPT_TPL.format(text="오늘 기분이 좋다"),
                grammar=SENT_GRAMMAR,
                max_tokens=4,
                timeout=25.0,
                track_stream=False,
            )
            dt = (time.perf_counter() - t0) * 1000.0
            with self._lock:
                self._ready = True
            print(f"[LLM] {self._model_name} ready & prompt-cached ({dt:.0f} ms)", flush=True)
        except Exception as e:
            print(f"[LLM] Warmup failed: {e}", flush=True)
            with self._lock:
                self._ready = self._is_healthy()

    def _call_llm(
        self,
        user_content: str,
        grammar: str = "",
        max_tokens: int = 8,
        timeout: float = 12.0,
        stream_mode: str = "sentiment",
        display_prompt: str = "",
        track_stream: bool = True,
    ) -> Tuple[str, float]:
        payload = {
            "messages": [
                {"role": "user", "content": user_content},
            ],
            "max_tokens": max_tokens,
            "temperature": 0.0 if grammar else 0.3,
            "cache_prompt": True,
            "stream": bool(track_stream),
        }
        if grammar:
            payload["grammar"] = grammar
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self._base_url}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
        )

        with self._call_lock:
            t0 = time.perf_counter()
            if not track_stream:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    resp = json.loads(r.read())
                dt = (time.perf_counter() - t0) * 1000.0
                content = (resp["choices"][0]["message"]["content"] or "").strip()
                return content, dt

            shown_prompt = (display_prompt or user_content).strip()
            with self._lock:
                self._generating = True
                self._stream_seq += 1
                self._stream_mode = stream_mode
                self._stream_prompt = shown_prompt
                self._stream_text = ""
                self._stream_tokens = []
                self._stream_token_count = 0
                self._stream_ttft_ms = 0.0
                self._stream_tok_s = 0.0
                self._stream_elapsed_ms = 0.0
                self._stream_done = False
                self._stream_ts = time.strftime("%H:%M:%S")

            chunks: list[str] = []
            first_tok_t: Optional[float] = None
            tok_count = 0
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    for raw_line in r:
                        line = raw_line.decode("utf-8", errors="ignore").strip()
                        if not line or not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            evt = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        choices = evt.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or {}
                        piece = delta.get("content")
                        if piece:
                            now = time.perf_counter()
                            if first_tok_t is None:
                                first_tok_t = now
                            chunks.append(piece)
                            tok_count += 1
                            elapsed_ms = (now - t0) * 1000.0
                            ttft_ms = (first_tok_t - t0) * 1000.0
                            gen_s = max(now - first_tok_t, 1e-3)
                            tok_s = (tok_count / gen_s) if tok_count > 1 else (1000.0 / max(elapsed_ms, 1.0))
                            with self._lock:
                                self._stream_text = "".join(chunks)
                                self._stream_tokens = list(chunks[-64:])
                                self._stream_token_count = tok_count
                                self._stream_ttft_ms = round(ttft_ms, 1)
                                self._stream_tok_s = round(tok_s, 2)
                                self._stream_elapsed_ms = round(elapsed_ms, 1)
            finally:
                dt = (time.perf_counter() - t0) * 1000.0
                final_text = "".join(chunks).strip()
                with self._lock:
                    self._generating = False
                    self._stream_done = True
                    self._stream_elapsed_ms = round(dt, 1)
                    if final_text:
                        self._stream_text = final_text
                    if tok_count > 0 and first_tok_t is not None:
                        gen_s = max(time.perf_counter() - first_tok_t, 1e-3)
                        if tok_count > 1:
                            self._stream_tok_s = round(tok_count / gen_s, 2)
                    self._last_llm_ms = round(dt, 0)
                    if final_text:
                        self._stream_history.insert(
                            0,
                            {
                                "mode": stream_mode,
                                "prompt": shown_prompt[:120],
                                "text": final_text[:280],
                                "tokens": tok_count,
                                "ttft_ms": self._stream_ttft_ms,
                                "tok_s": self._stream_tok_s,
                                "elapsed_ms": round(dt, 1),
                                "ts": self._stream_ts,
                            },
                        )
                        self._stream_history = self._stream_history[:6]
            return final_text, dt

    def generate_stream_async(self, prompt: str, max_tokens: int = 48) -> bool:
        """Launch a live multi-token streaming generation for the dashboard playground."""
        clean = (prompt or "").strip()
        if not clean:
            return False
        with self._lock:
            if not self._ready or self._generating:
                return False

        def _worker() -> None:
            try:
                self._call_llm(
                    clean,
                    grammar="",
                    max_tokens=max(8, min(int(max_tokens), 96)),
                    timeout=35.0,
                    stream_mode="playground",
                    display_prompt=clean,
                    track_stream=True,
                )
            except Exception as e:
                with self._lock:
                    self._generating = False
                    self._stream_done = True
                    self._stream_text = f"(Error: {e})"

        threading.Thread(target=_worker, name="llm-playground-stream", daemon=True).start()
        return True

    def analyze(self, text: str, emotion_tag: str) -> dict:
        """Routes utterance via deterministic fast-path + Gemma 3 270M GBNF inference.

        Returns unified result dict:
        - intent: 'calc' | 'count' | 'sentiment'
        - For 'calc' / 'count': numeric_answer, beep_count, answer_text, led_color
        - For 'sentiment': sentiment ('positive'|'negative'|'neutral'), led_color
        """
        curr = (text or "").strip()
        with self._lock:
            prev = self._last_statement
            llm_ready = self._ready

        raw_llm = ""
        llm_ms = 0.0

        # --- 1. Check Arithmetic Calculation FIRST (beats false count/sentiment routing) ---
        fb_math = _extract_math_fallback(curr)
        has_two_nums = len(re.findall(r"[0-9]+|[일이삼사오육칠팔구십]", curr)) >= 2
        looks_like_math = any(
            k in curr for k in ("더하", "도하", "고하", "빼", "곱", "나누", "제곱", "승", "루트", "합치", "플러스", "마이너스", "몇이야", "몇이지", "몇야", "얼마")
        ) or (has_two_nums and curr.rstrip(" ").endswith("?"))
        if fb_math is None and llm_ready and curr and looks_like_math:
            # Fallback to Gemma 3 270M GBNF expression extractor for STT-garbled / indirect spoken math
            try:
                raw_llm, llm_ms = self._call_llm(
                    MATH_PROMPT_TPL.format(text=curr),
                    grammar=MATH_GRAMMAR,
                    max_tokens=10,
                    timeout=10.0,
                    stream_mode="math",
                    display_prompt=curr,
                    track_stream=True,
                )
                val_llm = safe_eval_math(raw_llm)
                if val_llm is not None:
                    fb_math = (raw_llm, val_llm)
            except Exception as e:
                raw_llm = f"err:{e}"

        if fb_math is not None:
            expr, val = fb_math
            with self._lock:
                self._last_llm_ms = round(llm_ms, 0)
                self._last_raw_json = raw_llm or f"calc:{expr}"
            is_int = abs(val - round(val)) < 1e-6
            num_ans = int(round(val)) if is_int else round(val, 2)
            beep_n = min(int(round(val)) if val >= 0 else 0, 25)
            pretty_expr = expr.replace("**", "^").replace("*", "×").replace("/", "÷")
            return {
                "intent": "calc",
                "expr": expr,
                "numeric_answer": num_ans,
                "beep_count": beep_n,
                "answer_text": f"{pretty_expr} = {num_ans}",
                "led_color": "yellow",
                "sentiment": "none",
                "reason": f"calc({expr})={num_ans}",
                "llm_ms": round(llm_ms, 0),
                "llm_raw": raw_llm or f"calc:{expr}",
            }

        # --- 2. Check Word Counting Intent ---
        fb_count = _extract_count_fallback(curr)
        if fb_count is not None:
            target, scope = fb_count
            if any(k in curr for k in ("방금", "아까", "이전", "앞")):
                scope = "prev"
            cnt, used_scope = _count_target_accurately(target, scope, prev, curr)
            with self._lock:
                self._last_llm_ms = 0.0
                self._last_raw_json = f"count:{target}"
            return {
                "intent": "count",
                "target": target,
                "scope": used_scope,
                "numeric_answer": cnt,
                "beep_count": min(max(int(cnt), 0), 25),
                "answer_text": f"'{target}' x {cnt}회 ({'이전 문장' if used_scope == 'prev' else '현재 문장'})",
                "led_color": "magenta",
                "sentiment": "none",
                "reason": f"count({target})={cnt}",
                "llm_ms": 0.0,
                "llm_raw": f"count:{target}",
            }

        # --- 3. Sentiment Analysis (Gemma 3 270M GBNF ~1.0s + SenseVoice emotion + lexicon) ---
        lex_sent, lex_reason, lex_score = classify_sentiment(curr, emotion_tag)
        llm_sent = ""
        if llm_ready and curr:
            try:
                raw_llm, llm_ms = self._call_llm(
                    SENT_PROMPT_TPL.format(text=curr),
                    grammar=SENT_GRAMMAR,
                    max_tokens=4,
                    timeout=10.0,
                    stream_mode="sentiment",
                    display_prompt=curr,
                    track_stream=True,
                )
                v = raw_llm.strip().lower()
                if v in ("positive", "negative", "neutral"):
                    llm_sent = v
            except Exception as e:
                raw_llm = f"err:{e}"

        with self._lock:
            self._last_llm_ms = round(llm_ms, 0)
            self._last_raw_json = raw_llm
            if curr:
                self._last_statement = curr

        # Fuse strong acoustic/lexicon cues with Gemma 3 270M semantic classification
        is_plain_question = curr.endswith("?") or any(
            curr.rstrip("?.! ").endswith(q) for q in ("어때", "어때요", "뭐야", "뭐예요", "인가요", "일까")
        )
        if abs(lex_score) >= 1.4:
            final_sent = lex_sent
            reason = f"{lex_reason}" + (f" | gemma3:{llm_sent}" if llm_sent else "")
        elif is_plain_question and abs(lex_score) < 0.5:
            final_sent = "neutral"
            reason = f"question_neutral (gemma3:{llm_sent})"
        elif llm_sent:
            final_sent = llm_sent
            reason = f"gemma3:{llm_sent}" + (f" ({lex_reason})" if lex_reason else "")
        else:
            final_sent = lex_sent
            reason = lex_reason

        color_map = {"positive": "green", "negative": "red", "neutral": "blue"}
        label_map = {"positive": "긍정 (POSITIVE)", "negative": "부정 (NEGATIVE)", "neutral": "중립 (NEUTRAL)"}
        return {
            "intent": "sentiment",
            "numeric_answer": None,
            "beep_count": 0,
            "answer_text": label_map[final_sent],
            "led_color": color_map[final_sent],
            "sentiment": final_sent,
            "reason": reason,
            "llm_ms": round(llm_ms, 0),
            "llm_raw": raw_llm,
        }

    def get_state(self) -> dict:
        with self._lock:
            return {
                "ready": self._ready,
                "model": self._model_name,
                "last_statement": self._last_statement,
                "last_llm_ms": self._last_llm_ms,
                "last_raw_json": self._last_raw_json,
                "generating": self._generating,
                "stream": {
                    "seq": self._stream_seq,
                    "mode": self._stream_mode,
                    "prompt": self._stream_prompt,
                    "text": self._stream_text,
                    "tokens": list(self._stream_tokens),
                    "token_count": self._stream_token_count,
                    "ttft_ms": self._stream_ttft_ms,
                    "tok_s": self._stream_tok_s,
                    "elapsed_ms": self._stream_elapsed_ms,
                    "done": self._stream_done,
                    "ts": self._stream_ts,
                },
                "history": list(self._stream_history),
            }

    def close(self) -> None:
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=2.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
