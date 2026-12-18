# 离线推理 API

默认地址为 `http://127.0.0.1:8765`。所有 HTTP 请求和 WebSocket 握手都需要 `Authorization: Bearer <key>`。客户端负责保存历史、分句和播放，三个接口可分别调用。

## 运行环境

以下路径相对于仓库根目录，描述已验证的 Xavier 环境。模型、参考音频和编译产物需另行准备。

- [启动脚本](../services/runtime.sh)使用 `.venv/m5/bin/python`（Python 3.10），从 `.tools/http310`、`.tools/asr310`、`.tools/m5-site` 加载依赖。
- [SenseVoice](../ff_engine/sense.py) 使用 CPU；[Qwen](../llm/qwen3-4b/xavier/README.md) 需要 llama.cpp b8500、专用 CUDA 库和[带调度检查点的服务程序](../services/build-gate.py)；[LongCat](../tts/longcat/README.md) 需要本地运行库、模型及参考音频。
- 执行 `./services/runtime.sh`，预热结束后开始监听。`FF_BIND`、`FF_PORT`、`FF_KEY_FILE` 可覆盖监听地址、端口和密钥文件。默认密钥文件 `~/.config/futureform/runtime.key` 首次启动时生成。

模型预热完成后，另开终端检查：

```bash
key=$(cat ~/.config/futureform/runtime.key)
curl -fsS -H "Authorization: Bearer $key" http://127.0.0.1:8765/ready
```

`GET /ready` 就绪时返回 `200` 和 `{"ready":true,"active":[]}`（空闲示例），未就绪时返回 `503`。`GET /health` 查看进程状态，`GET /v1/capabilities` 查看并发限制和音频格式。

## 会话与取消

整个服务同一时间只接受一个活跃会话；在该会话内，ASR、LLM 和 TTS 各允许一个活动请求。用 `X-Session-ID` 标识会话（默认 `robot`），用 `X-Request-ID` 标识请求（默认随机生成）。标识为 1–64 个英文字母、数字、点、下划线或连字符。

中断回答时，用相同的会话标识向 `POST /v1/requests/{id}/cancel` 发送空请求。`202` 表示已受理，`404` 表示该会话没有此活动请求。若 LLM 和 TTS 都在运行，分别取消两路，客户端同时停止播放。已提交的 GPU 计算可能继续完成。

## 文本生成

`POST /v1/chat/completions` 接受 OpenAI 兼容的文本流式请求。请求体为 JSON，`stream` 必须为 `true`。`messages` 包含 1–64 条 `system`、`user` 或 `assistant` 文本消息。`max_tokens` 默认 96，范围 1–512；`temperature` 默认 0，范围 0–2。

```bash
curl -fsSN http://127.0.0.1:8765/v1/chat/completions \
  -H "Authorization: Bearer $key" -H "Content-Type: application/json" \
  -H "X-Request-ID: reply-1" \
  -d '{"model":"ff-qwen3-4b","stream":true,"messages":[{"role":"user","content":"你好"}]}'
```

从 SSE 的 `data:` 事件读取 `choices[0].delta.content`，跳过没有文本的增量。`data: [DONE]` 表示正常结束。

可选的 `POST /v1/prefill` 只需提交 `{"messages":[...]}`，最后一条须为 `system` 或 `assistant`。成功返回 `state: "primed"` 和缓存统计。正式请求仍需提交完整消息。预填忙或被取消时可直接跳过，见[预填测试](optimization.md#上下文预填)。

## 语音识别与合成

每个 WebSocket 连接处理一次请求。先等服务端返回 `ready`，再发送输入，同时接收输出。控制消息使用 UTF-8 JSON 文本帧，音频使用单声道 PCM16LE 二进制帧，不带 WAV 文件头。下面的箭头表示消息方向。

### 语音识别

连接 `ws://127.0.0.1:8765/v1/asr/stream`，输入 16 kHz 音频，总时长不超过 30 秒。每帧需包含完整采样点。例如 40 ms 对应 1,280 字节。

```text
服务端 → {"type":"ready","id":"asr-1","rate":16000}
客户端 → [二进制 PCM，可多次发送]
客户端 → {"type":"end"}
服务端 → {"type":"final","text":"你好"}
```

静音达到判停阈值时，服务端可提前返回 `final`。此时停止上传，不必再发 `end`。只返回最终识别结果。

### 语音合成

连接 `ws://127.0.0.1:8765/v1/tts/stream`，每次 `append` 发送 1–256 个字符，不能全为空白。每段返回一包 24 kHz 音频，按收到的顺序拼接。

```text
服务端 → {"type":"ready","id":"tts-1","rate":24000}
客户端 → {"type":"append","text":"你好。"}
客户端 → {"type":"append","text":"今天天气怎么样？"}
服务端 → [第一段 PCM]
客户端 → {"type":"end"}
服务端 → [第二段 PCM]
服务端 → {"type":"done","packets":2}
```

`end` 只表示输入结束，收到 `done` 才表示音频已全部发完。两种连接都可发送 `{"type":"cancel"}` 取消，服务端可返回 `{"type":"cancelled"}`。

## 错误处理

HTTP 错误示例：`{"error":{"message":"busy","code":"busy"}}`。`400` 检查参数，`401` 检查密钥，`409 busy` 检查活动会话、重复请求 ID 或同类请求冲突，`503` 检查模型状态。

WebSocket 建连后，错误消息形如 `{"type":"error","code":"invalid_input"}`。其他错误码包括 `timeout` 和 `worker_failed`。等待下一项输入的超时为 30 秒，单次连接处理上限为 180 秒。若未收到正常结束消息就断线，不应将已有内容当作完整结果。

## 本机验证

服务运行期间可执行 `./services/runtime.sh -m tests.check_server`。该[检查脚本](../tests/check_server.py#L61-L77)依赖指定的 `models/asr/audio/01.wav` 和对应识别文本，不能直接换成任意录音。客户端封装见 [Python SDK](../sdk/futureform_client.py)。
