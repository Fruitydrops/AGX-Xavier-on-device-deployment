# Offline voice inference on Jetson AGX Xavier

**English** · [简体中文](README.zh-CN.md) · [API reference (Chinese)](docs/api.md) · [Python SDK](sdk/futureform_client.py)

Run Mandarin speech recognition, text generation and speech synthesis offline on a single Jetson AGX Xavier. Each model stays in memory and exposes a separate API.

```text
Client → Xavier inference service
         ├── ASR  Speech recognition   SenseVoiceSmall INT8   CPU
         ├── LLM  Text generation      Qwen3-4B Q4_K_M        GPU
         └── TTS  Speech synthesis     LongCat Q8_0           GPU
```

The service handles one active session at a time. The client manages history, phrase boundaries and playback. It can send the first phrase to LongCat while Qwen is still generating the rest of the reply.

## Xavier optimizations

- Qwen: single-warp reductions and prefix prefill.
- LongCat: cached reference features, optimized VAE decoding and Q8 tiling.
- GPU scheduling: priority for the first two TTS phrases.

[Optimization notes and measurements (Chinese)](docs/optimization.md)

## Speech response time

From the end of user speech to the first 1.4 seconds of audio ready, median latency was **1,453 ms** on Xavier and **1,577 ms** in a historical cloud API run. Each test used ten recordings and a different model stack. Only the cloud measurement includes network transfer. Neither measures playback. [Method and data](docs/optimization.md#语音响应时间)

## Start the service

Tested on Jetson AGX Xavier 32 GB with JetPack 5.1.8, CUDA 11.4 and Python 3.10. The repository contains source, patches and experiment logs. Model weights, reference audio and native runtimes must be provisioned separately. See [LLM build dependencies](DEPENDENCIES.md) and [runtime layout](docs/api.md#运行环境).

On a provisioned Xavier, start the gateway from the repository root:

```bash
./services/runtime.sh
```

Once the models are warm, open another terminal. Use the key generated at first launch to check readiness and stream a reply:

```bash
key=$(cat ~/.config/futureform/runtime.key)
curl -fsS -H "Authorization: Bearer $key" http://127.0.0.1:8765/ready

curl -fsSN http://127.0.0.1:8765/v1/chat/completions \
  -H "Authorization: Bearer $key" \
  -H 'Content-Type: application/json' \
  -d '{"model":"ff-qwen3-4b","stream":true,"messages":[{"role":"user","content":"请用一句话解释什么是回声。"}]}'
```

Speech recognition and synthesis use WebSocket. See the [API examples](docs/api.md). The gateway has passed loopback tests; cross-device latency has not been measured.

Built with [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx), [llama.cpp](https://github.com/ggml-org/llama.cpp) and [audio.cpp](https://github.com/0xShug0/audio.cpp).

## Repository layout

```text
asr/sensevoice_small/   Speech recognition
llm/qwen3-4b/           Text generation and CUDA tuning
tts/longcat/            Speech synthesis and CUDA tuning
ff_engine/              Inference gateway and model lifecycle
services/               Service launchers and GPU scheduling
sdk/                    Python client
tests/                  Acceptance checks and results
pipeline/               End-to-end replay and benchmarks
experiments/            Historical experiments by task and model
docs/                   API reference and optimization notes
```
