#!/usr/bin/env python3
"""Verify EdgeLLMRouter across Korean math, multi-turn word count, and sentiment."""
import time
from llm_router import EdgeLLMRouter

r = EdgeLLMRouter()
for _ in range(30):
    if r.get_state()["ready"]:
        break
    time.sleep(0.5)
print("LLM READY:", r.get_state()["ready"], flush=True)

CASES = [
    ("2+3은 몇이야?", "NEUTRAL"),
    ("6*2는 몇이야?", "NEUTRAL"),
    ("이 더하기 삼은 몇이야?", "NEUTRAL"),
    ("나는 딸기 케이크랑 딸기 우유랑 딸기가 좋아", "HAPPY"),
    ("내가 방금 문장에서 딸기를 몇번 말했어?", "NEUTRAL"),
    ("사과 딸기 딸기 바나나에서 딸기를 몇번 말했어?", "NEUTRAL"),
    ("오늘 진짜 기분 안 좋았어", "ANGRY"),
]
for txt, emo in CASES:
    res = r.analyze(txt, emo)
    print(
        f"{res['intent']:9s} | ans={res['answer_text']:28s} | beeps={res['beep_count']:2d} | "
        f"LED={res['led_color']:7s} | llm={res['llm_ms']:5.0f}ms | raw={res['llm_raw']}",
        flush=True,
    )
