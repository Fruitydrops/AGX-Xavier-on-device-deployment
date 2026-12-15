# Xavier LLM / 2026-12-15

llama.cpp b8500 (342d6125bcda31f8bbda5df4a74afcf4b2d8c681), MAXN + jetson_clocks, SM72, one slot, 4096 context, temperature 0, reasoning off. `./locked.sh MODEL.gguf gpu` or `cpu`. Only compare complete runs. No microphone, TTS or actuation. CPU mode requests 0 GPU layers, not a CPU-only build.

12 Chinese turns from robot-dev d816aea / FutureForm-demo/conversation-06.csv; last three turns retained. TTFT = first nonblank stream text. Phrase = SentenceChunker(6,30,16) or stream end. P90 nearest rank. Normal allows server cache; prime adds a disposable one-token response to 嗯 before the timed request. Report prime_ms separately: overlap not guaranteed. Initial 19:23:59 run excluded (closing think tag). Historical API and RK3588 figures are external references, not paired runs. Answers vary, changing context and phrase lengths.

Qwen3.5-4B 19:29:48: median cache_n=0 with dummy priming. Server checked checkpoint position 124 against common prefix 119, then forced full reprocessing. See tools/server/server-context.cpp:2377,2549. Try prefill of the exact prefix up to but excluding the next user text, without access to the next question. Compare cache_n, prompt_n, TTFT, phrase, prime_ms and answers.
