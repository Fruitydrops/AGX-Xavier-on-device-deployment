Model | Decode tok/s | TTFT P50 ms | Phrase P50 ms | Phrase P90 ms | Precompute P50 ms
---|---:|---:|---:|---:|---:
RK3588 0.6B Q8 | — | 116.0 | 307.0 | 530.0 | 518.0
Cloud API | — | 226.5 | 338.5 | 392.0 | —
Qwen3-1.7B-Q4_K_M | 43.71 | 101.3 | 281.65 | 310.5 | 222.25
Qwen3-1.7B-Q8_0 | 34.9 | 104.25 | 344.05 | 383.3 | 160.85
Qwen3-4B-Instruct-2507-Q4_K_M | 20.69 | 151.3 | 524.95 | 648.5 | 485.1
Qwen3.5-2B-Q4_K_M | 36.61 | 182.95 | 398.55 | 427.7 | 291.6
Qwen3.5-4B-Q4_K_M | 17.62 | 296.25 | 739.7 | 805.5 | 661.25
Qwen3-4B-Instruct-2507-Q4_K_M-followup-20261215-195934-trace phrase | — | 149.3 | 525.05 | 648.3 | 483.9
Qwen3-4B-Instruct-2507-Q4_K_M-followup-20261215-195934-trace early | — | 149.3 | 395.15 | 476.0 | 483.9

### Dec 17: paired first-phrase policy replay
Run `python3 matrix.py` here. For a new cloud trace, run cloud_llm.py on RK from robot-dev ad482dd with the historical API Python environment and PYTHONPATH including repository root, placing a copy of `results/tune/*base-*jsonl` beside the script as local12.jsonl. Keep only JSON lines as results/flash12.jsonl. Qwen Flash, temperature 0, thinking off, one discarded warmup. Same normalized system prompt and last 3 AGX question/answer pairs as context, not independent cloud history. AGX uses saved Q4 trace with prefix precompute excluded. Measure event arrival, no chunker runtime or audio. Same raw stream per policy within each backend. 0 = SentenceChunker(6,30,16), 6/4 add comma trigger, 3 follows review.py guarded policy (conditional starts, digit before ASCII comma, strong punctuation; not the original hard cap). Length includes punctuation. Single run per question; no naturalness rating inferred.

First phrase P50/P90 ms, original / 6 / 4 / guarded 3: Flash 266/374, 246/358, 238/358, 224/358; AGX 527/645, 442/598, 396/475, 337/446. Historical RK and API above are separate runs.
