# FutureForm AGX 推理 API v1 · 本机验收版

## 运行与检查

在 AGX 的 `~/Futureform` 执行 `./services/runtime.sh`。默认绑定 `127.0.0.1:8765`，鉴权文件默认 `~/.config/futureform/runtime.key`，第一次启动自动创建。可通过 `FF_BIND`、`FF_PORT`、`FF_KEY_FILE` 覆盖。`services/ff-runtime.service` 是可选用户服务模板，需独占网关端口和内部 `127.0.0.1:18181`。预热完成后才开始监听。模型和依赖均从板内存储加载。

```bash
cd ~/Futureform
./services/runtime.sh -m ff_engine.check_server
FF_CONTRACT_PATH=/path/to/peer/source ./services/runtime.sh -m ff_engine.check_sdk 10
```

第二项需要 `872942417d7d067d70bd951f53221b4449e5f0de` 的 Face OS/RoboTalker 契约和算法源文件，仅用于验证。SDK 只依赖 Python 3.10+、aiohttp、NumPy 和调用方传入的两种数据类型。服务端使用板内 Python 3.10、`.tools/http310`、`.tools/asr310` 和 `.tools/m5-site`；HTTP 依赖离线包在 `.cache/ff-http310`，校验清单 `services/http310.sha256`。从已有 b8500 构建目录执行 `python3 services/build-gate.py` 可重建 `.tools/ff-server/llama-server`。

## 接口

所有请求使用 `Authorization: Bearer <key>`。SDK 为同一引擎生成共享的 `X-Session-ID`，每路请求另有 `X-Request-ID`。手写客户端可省略，默认会话为 `robot`。标识限 1–64 位英数字、点、下划线或连字符。每种模型一个活动请求；重号、同类并发、跨会话并发返回 HTTP 409。鉴权失败 401。禁用候选回答和候选语音；离线配置应关闭 `speculative_llm_enabled` 和 `speculative_speech_enabled`。

| 接口 | 用法 |
|---|---|
| `GET /health`、`GET /ready`、`GET /v1/capabilities` | 进程状态、模型就绪、能力与格式 |
| `WS /v1/asr/stream` | 一个连接一轮。收到 `ready` 后发送单声道 16 kHz PCM16LE 二进制帧，最长 30 秒。40ms 判停步长，120ms 内部试识别，500ms 静音门限。自动定稿，或文本消息 `{"type":"end"}` 主动结束；返回 `{"type":"final","text":"…"}`。无对外 partial。 |
| `POST /v1/prefill` | `{"messages":[...]}`，截止到 system 或上一条 assistant。返回 `primed` 及缓存统计；忙或被抢占返回 409。 |
| `POST /v1/chat/completions` | OpenAI 流式子集。模型 `ff-qwen3-4b`，`stream:true`，文本 `messages`，`temperature` 默认 0，`max_tokens` 默认 96、上限 512。SSE 增量至 `[DONE]`。 |
| `WS /v1/tts/stream` | 一个连接一轮。`ready` 后多次发送 `{"type":"append","text":"可朗读短语"}`，单段 1–256 字符，输入结束发 `{"type":"end"}`。每段一个 24 kHz 单声道 PCM16LE 二进制消息，整轮仅一次 `{"type":"done","packets":N}`。 |
| `POST /v1/requests/{id}/cancel` | 同一会话取消活动请求，202 表示已受理，404 表示已结束。WS 也支持 `{"type":"cancel"}`。取消、异常断线和正常 EOF 分开处理。 |

WS 控制消息为 UTF-8 JSON。客户端等待 `ready` 后再发数据，上传和接收同时执行。输入空闲超时 30 秒，整路 WS 最长 180 秒。SDK 将 `done` 映射为唯一的空 `AudioChunk(is_final=True)`。早停时用 `aclosing` 关闭流。已发给 LongCat 的 CUDA 工作可能继续完成，由独立读取任务丢弃旧结果；不保证立刻释放 GPU。

## 客户端

```python
from futureform_client import RemoteOfflineEngine
from face_os.contracts.dialogue import AudioChunk, ASREvent

async with RemoteOfflineEngine(base_url, key, audio_chunk=AudioChunk,
                               asr_event=ASREvent) as engine:
    # 将三个 backend 交给同一个 Face OS 编排器。
    asr, llm, tts = engine.asr, engine.llm, engine.tts
    await run_dialogue(asr, llm, tts)  # 调用方的对话入口
```

可选 `await llm.prefill(history)` 的调用点在正式请求之前的空闲阶段，不能让正式请求排队等待预填。返回 False 表示跳过。实际 `llm.stream_reply(messages)` 始终带完整消息，服务端只复用共同 token 前缀。`/apply-template` 渲染到下一条用户消息开头，内部 b8500 `/completion` 取 1 个样本后丢弃，不向客户端发送或写入对话历史。抢占不能撤回已经提交的 GPU 批次。

## Face OS 职责与可提前数据

对接快照 `8729424`。`face_os/cognition/interaction/conversation.py:102–137` 按当前问题、说话人和话题选择历史。已确认 system、行为目录和稳定历史可预填；多人场景的当前身份、目标对象、近音证据和回忆锚点可能到定稿才确定。`orchestrator.py:318–342` 的历史视图可能把已说内容包装在 `<say>` 中；预填必须使用同一视图。不要由 AGX 猜测或提交会话历史。

`behavior_protocol.py:164–184` 定义 `<behavior action="动作名"/>` 与 `<say>台词</say>`。`orchestrator.py:192–282,505–545,551–585` 处理显式动作、模型标签、语义触发及过滤；`face_os/control/output.py:545–578` 交给 BehaviorController 检查优先级和冷却。`speech_text.py:12–27` 做 NFKC、过滤控制字符、合并空白及空内容筛除。`sentence_chunker.py:42–81` 使用标点和长度规则，`LLMInteraction/config/default.yaml:7–11` 配置 6/30/12。服务只接收可朗读文本，不解析动作。收到实际短语后，前两包在下一次 `llama_decode()` 前让渡，PCM 返回即释放，单次等待上限 1100ms。

## 测量范围

`services/locked-prefill.sh --growing` 与 `--rolling` 在已就绪的本机服务上锁频对照，记录请求到第一个非空文本增量的毫秒数。测试限制每次输出 12 token；对照从指定上一轮状态开始，单槽 KV 保留，禁用跨请求 RAM 历史池。追加历史 5 组，P50 174.4→154.9，预填 155.3；三轮滚动窗口 7 组，P50 671.5→156.2，预填 632.6。两组逐字一致各 3 组。预填是计算前移；不包含网络、ASR 或 TTS，不能直接外推为整轮收益。窗口长度不是对方默认的 12 条消息。

10 轮 SDK 检查采用板内录音、真实模型、对方的 `SentenceChunker`、`normalize_speech_text`、`AudioChunk` 和 `pcm_windows`，不包含完整行为编排、跨板网络、NPU 或播放。原始记录在 `ff_engine/results/`。
