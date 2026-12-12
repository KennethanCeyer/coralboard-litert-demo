#!/usr/bin/env python3
"""Benchmark Qwen2.5-0.5B-Instruct Q4_K_M on Coralboard llama-server."""
import json
import time
import urllib.request

print("health:", urllib.request.urlopen("http://127.0.0.1:8091/health", timeout=5).read().decode())

SYS_PROMPT = (
    "You are an edge assistant. Output ONLY compact JSON without markdown.\n"
    "Rules:\n"
    "1) Arithmetic question -> {\"intent\":\"calc\",\"expr\":\"<math expr using + - * />\",\"answer\":<number>}\n"
    "2) Counting occurrences of a word -> {\"intent\":\"count\",\"target\":\"<exact word to count>\",\"scope\":\"prev\" or \"curr\"}\n"
    "3) Otherwise sentiment -> {\"intent\":\"sentiment\",\"sentiment\":\"positive\" or \"negative\" or \"neutral\"}"
)

TESTS = [
    ("prev: (none)\ncurr: 2+3은 몇이야?", "math_2+3"),
    ("prev: (none)\ncurr: 6*2는 몇이야?", "math_6*2"),
    ("prev: (none)\ncurr: 이 더하기 삼은 몇이야?", "math_ko_2+3"),
    ("prev: 나는 딸기 케이크랑 딸기 우유랑 딸기가 좋아\ncurr: 내가 방금 문장에서 딸기를 몇번 말했어?", "count_prev"),
    ("prev: (none)\ncurr: 딸기 사과 딸기 바나나 딸기 중에서 딸기 몇번 말했어?", "count_curr"),
    ("prev: (none)\ncurr: 오늘 기분 너무 좋았어", "sent_pos"),
    ("prev: (none)\ncurr: 오늘 진짜 기분 안 좋았어", "sent_neg"),
    ("prev: (none)\ncurr: 지금 시간은 열시야", "sent_neu"),
]

for user_msg, tag in TESTS:
    body = json.dumps({
        "messages": [
            {"role": "system", "content": SYS_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        "max_tokens": 48,
        "temperature": 0.0,
        "cache_prompt": True,
    }).encode("utf-8")
    req = urllib.request.Request(
        "http://127.0.0.1:8091/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=25) as r:
        resp = json.loads(r.read())
    dt = (time.perf_counter() - t0) * 1000.0
    print(f"{tag:12s} {dt:6.0f}ms -> {resp['choices'][0]['message']['content']}")
