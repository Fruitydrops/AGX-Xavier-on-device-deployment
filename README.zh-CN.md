# Jetson AGX Xavier 离线语音推理

[English](README.md) · **简体中文** · [API 文档](docs/api.md) · [Python SDK](sdk/futureform_client.py)

在一台 Jetson AGX Xavier 上离线运行中文语音识别、文本生成和语音合成。三个模型常驻内存，分别提供独立接口。

```text
客户端 → Xavier 推理服务
         ├── ASR  语音识别    SenseVoiceSmall INT8   CPU
         ├── LLM  文本生成    Qwen3-4B Q4_K_M        GPU
         └── TTS  语音合成    LongCat Q8_0           GPU
```

服务一次处理一个会话。客户端负责对话历史、分句和播放，可以边接收 Qwen 的回答，边把写好的句子交给 LongCat 合成。

## Xavier 推理优化

- Qwen：单 Warp 归约、上下文预填。
- LongCat：参考特征缓存、VAE 解码优化、Q8 分块。
- GPU 调度：前两段语音合成优先。

[优化记录与实测数据](docs/optimization.md)

## 语音响应时间

从用户说完到备好前 1.4 秒语音，Xavier 板内耗时中位数为 **1,453 ms**，历史云端 API 为 **1,577 ms**。两组各回放 10 条录音，使用不同模型，只有云端计入网络传输。两组均未测量实际播放。[测试条件与原始记录](docs/optimization.md#语音响应时间)

## 启动服务

测试环境为 Jetson AGX Xavier 32 GB、JetPack 5.1.8、CUDA 11.4 和 Python 3.10。仓库包含源码、补丁和实验记录。模型权重、参考音频和运行库需另行准备。参见 [LLM 构建依赖](DEPENDENCIES.md)和[服务运行环境](docs/api.md#运行环境)。

在已配置的 Xavier 上，从仓库根目录启动：

```bash
./services/runtime.sh
```

等模型预热完成后，另开终端，用首次启动时生成的密钥检查服务并发起一次流式对话：

```bash
key=$(cat ~/.config/futureform/runtime.key)
curl -fsS -H "Authorization: Bearer $key" http://127.0.0.1:8765/ready

curl -fsSN http://127.0.0.1:8765/v1/chat/completions \
  -H "Authorization: Bearer $key" \
  -H 'Content-Type: application/json' \
  -d '{"model":"ff-qwen3-4b","stream":true,"messages":[{"role":"user","content":"请用一句话解释什么是回声。"}]}'
```

语音识别和合成使用 WebSocket，见 [API 调用示例](docs/api.md)。目前已验证本机回环调用，尚未测量跨板延迟。

本项目基于 [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)、[llama.cpp](https://github.com/ggml-org/llama.cpp) 和 [audio.cpp](https://github.com/0xShug0/audio.cpp)。

## 目录结构

```text
asr/sensevoice_small/   语音识别
llm/qwen3-4b/           文本生成与 CUDA 优化
tts/longcat/            语音合成与 CUDA 优化
ff_engine/              推理网关与模型管理
services/               服务启动与 GPU 调度
sdk/                    Python 客户端
tests/                  验收脚本与测试记录
pipeline/               端到端回放与性能基准
experiments/            历史实验，按模型类别和名称归档
docs/                   接口说明与优化记录
```
