# AGX 离线推理引擎 · 接口草案 v0.1

> 早期方案归档。已实现的分路 HTTP/WS 接口、SDK 和运行说明见[离线推理 API](../docs/api.md)，本文件仅保留早期单连接方案。

## 部署与职责

AGX 在本机运行 SenseVoiceSmall INT8、Qwen3-4B-Instruct-2507 Q4_K_M 和 LongCat Q8 两步。鲁班猫持有音频设备、对话历史、系统提示词、行为解析、打断决策、RoboTalker 与播放时钟。离线模式整体选择 AGX 后端组，故障显式返回；云端模式由 Face OS 另行选择。

| AGX 目录 | 当前用途 |
|---|---|
| `asr/sensevoice_small/` | SenseVoice 初始化、端点实验、录音回放；`runtime.py` 依赖命令行和测试数据 |
| `llm/qwen3-4b/`、`services/` | 前缀预填、内核对照、`llm.sh` 启动本机鉴权 llama-server；`qwen-backend.sh` 默认 fast |
| `tts/longcat/` | SM72 构建、模型校验、常驻 CLI 的 JSON 行输入和带长度的 PCM 输出 |
| `pipeline/` | 集成基准、资源让渡试验、供音窗口模型、历史记录 |
| `experiments/tts/m5/`、`experiments/tts/zipvoice/` | 历史 M5、ZipVoice 路径 |
| `models/`、`.tools/`、`.venv/` | 持久权重、运行库与 Python 环境；独立于 Git |
| `ff_engine/` | 引擎包；现有 `longcat.py`、`audio.py` |

## 客户端约定

参考鲁班猫 `d816aea:LLMInteraction/core/interfaces.py:18–53`，公共主线 `c7f2144` 与对接快照 `8729424:face_os/contracts/interfaces.py:18–53`。应用通过一个 `RemoteOfflineEngine` 管理连接和轮次，分别向现有编排器注入 `engine.asr`、`engine.llm`、`engine.tts`。三者共享资源调度；各自 `close()` 只关闭对应逻辑流，连接由引擎统一释放。

| 方法 | 输入 | 异步输出 |
|---|---|---|
| `asr.transcribe(chunks)` | `AsyncIterator[AudioChunk]` | `ASREvent`，可选 partial，单次 final 或 error |
| `llm.stream_reply(messages)` | `list[ChatMessage]` | 原始文本增量 `str` |
| `tts.synthesize(text)` | 一个可朗读字符串 | `AudioChunk` 流 |
| `tts.synthesize_utterance(texts)` | `AsyncIterator[str]`，同一回复中的可朗读短语 | 一条连续的 `AudioChunk` 流 |

`8729424:face_os/cognition/dialogue/orchestrator.py:378–394` 在识别完成后构造消息；`:568–586` 对原始文本执行行为解析、方向过滤和切句；`:790–806` 规范化可朗读文本并提交整轮 TTS。因此兼容路径必须允许 ASR 定稿和可朗读文本经过客户端。默认禁止把原始 LLM token 直接送进 TTS。一个专用的整轮接口只适用于合作双方约定好上下文、文本过滤、分句和历史提交语义的场景。

## 传输提案（未部署）

一条经鉴权的双向 WebSocket 连接 `/v1/offline`。控制事件为 JSON，音频为二进制。端口、证书和设备地址由部署配置决定。`llama-server` 留在 AGX 回环接口。模型权重、KV 和中间张量留在板内。

1. `session.open` → `session.ready`：协商版本、采样率与能力。预热完成才返回 ready。
2. `asr.start` → 输入 PCM → `asr.partial`（可选）→ `asr.final`。自然判停由 AGX 处理；上游主动结束输入可发 `asr.end` 强制收尾。不得再次等待完整静音阈值。
3. `llm.start` 携带完整 `messages` → `llm.delta` → `llm.done`。历史以调用方为准；缓存只复用相同前缀，不把未播报或取消的回复自动提交为历史。
4. `tts.start` → 多次 `tts.append` → `tts.end`。文本仍在输入时允许返回 PCM；`tts.end` 仅表示输入结束，全部音频发完才返回 `tts.done`。单句复用同一流程。
5. `turn.cancel` → 立即废弃该轮的下游输出、取消解码、清理未执行任务、丢弃在途旧结果 → `turn.cancelled`。本地停止播放不等待远端确认。正常 EOF、取消、故障是不同终态。

控制消息示例：

```json
{"type":"tts.append","turn_id":17,"stream_id":3,"seq":0,"text":"你好，很高兴见到你。"}
```

轮次归属连接内会话，`turn_id` 单调递增；`stream_id` 在轮内唯一，区分并行或重复调用。二进制消息建议用 `!QII` 标头（轮次、流、序号），负载 PCM16LE、单声道，输入 16 kHz、输出 24 kHz；序号按流和方向从零递增。音频与终态同序发送。断线或序号异常返回错误，禁止跨轮拼接。首版每台 AGX 接纳一个活动对话，资源不足显式 `busy`，音频队列有界，控制通道不能被慢消费者阻塞。

## 音频与调度

接收端将 PCM16LE 除以 32768 转为 float32，保留 24 kHz。整轮结束时产生唯一空 `AudioChunk(is_final=True)`。不在每个短语后发 EOF，不重复插静音。`8729424:face_os/motion/speech/robotalker/robotalker_audio.py:149–211` 负责分窗、重叠和重采样到 16 kHz。`RoboTalker/stream_protocol.py` 是鲁班猫内部运动推理协议，不用作板间接口。

AGX 调度器接收同轮可朗读短语后，前两包优先 LongCat，PCM 就绪或达到让渡上限再继续 Qwen。生产实现应在解码步之间协作暂停，不能对共享服务直接套用基准的进程暂停。客户端分句、跨板往返、实际提示词和历史变化均需重新计时；基准 `supply:3:1100` 的本机成绩不能视为接入后的实测。

## 已验证范围

`tests/check_audio.py` 使用对接快照 `8729424` 的真实 `AudioChunk`、`pcm_windows`、重采样函数与 AGX LongCat。测试配置首窗 42 帧、首窗重叠 12 帧、次窗 60 帧、稳态 90 帧，非自适应模式。两段共 88064 个 24 kHz 样本，去除窗口重叠后得到 58709 个 16 kHz 样本，与整段重采样在绝对误差 1e-6 内一致。短句 14336 → 9557 样本。取消时只丢弃已提交段的结果，当前 CUDA 计算可能继续；复用同一子进程。测试不含网络、NPU、扬声器或实体设备。

下一验收点：常驻服务预热、三后端共享轮次、取消和断线恢复、标准录音跨进程回放、100 轮稳定性。分开记录 AGX 发包时间与客户端实际收包、首窗、T3、T6 和取消后首个新包时间。
