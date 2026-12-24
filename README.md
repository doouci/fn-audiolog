# 录音纪要（fn-audiolog）

飞牛 fnOS 应用：**24 小时监听 USB 麦克风 → 每 5 分钟切片 → 本地 AI 整段转写 → 说话人分离 → 大模型每日/每月/每年总结**。

一个应用窗口完成全部操作：录音、转写文字对照回看、按时间/关键词搜索、说话人命名、模型下载与切换、总结生成，全部在飞牛应用中心打开的「录音纪要」里完成，不额外暴露端口。

> 非飞牛官方应用，由社区开发者维护。

## 功能

- **24 小时录音**：只支持 **USB 麦克风**，应用内自动识别型号、可切换、支持热插拔（拔出提示，重插自动恢复采集）；每 5 分钟一段，结束后自动压缩为 opus 存档。
- **整段转写**：关闭实时流式，改为批量整段转写，远场 / 小声 / 多人对话更准。
  - CPU 通用版：Qwen3-ASR-1.7B / 0.6B（OpenVINO INT8）、SenseVoice-Small
  - NVIDIA CUDA 加速版：Qwen3-ASR-1.7B / 0.6B（FP16 / BF16，RTX 50 系自动 BF16）
- **说话人识别**：离线 NVIDIA Sortformer 4 人分离，可给说话人命名。
- **回看与搜索**：按日期 / 时段筛选，录音与文字对照播放，按时间、关键词搜索。
- **智能总结**：接入你自己的 OpenAI 兼容大模型（如 DeepSeek），生成每日 / 每月 / 每年总结，自动剔除歌词、电视、抖音、点读笔、噪音等无效内容；结果保存为 Markdown，存放在应用共享目录（文件管理器 → 录音纪要 → summaries）。
- **硬件自适应**：首次打开自动探测 CPU / 内存 / AVX2 / NVIDIA 显卡并推荐合适的语音模型，一键下载；模型页可查看推荐理由。

## 界面截图

| 实时 | 记录 |
| --- | --- |
| ![实时](docs/screenshots/01-live.png) | ![记录](docs/screenshots/02-hist.png) |

| 模型 | 总结 |
| --- | --- |
| ![模型](docs/screenshots/03-model.png) | ![总结](docs/screenshots/04-sum.png) |

## 支持范围

| 项目 | 要求 |
| --- | --- |
| 系统 | 飞牛 fnOS ≥ 1.2.1200，**x86_64**，CPU 支持 AVX2 |
| 内存 | ≥ 8 GB（Qwen 1.7B 推荐 ≥ 16 GB 且 ≥ 6 核） |
| 磁盘 | 可用 ≥ 20 GB（语音模型 1 ~ 5 GB） |
| 显卡（可选） | NVIDIA 显卡 + 驱动 ≥ 570 + `nvidia-container-toolkit`；显存 ≥ 4 GB 可用 0.6B，≥ 8 GB 可用 1.7B |
| 麦克风 | **仅 USB 麦克风**（不支持 3.5mm 模拟麦 / 主板声卡输入） |

无 USB 麦克风、无显卡、模型未下载时应用不会崩溃，会在界面上明确提示。

## 数据与隐私

- 录音与转写文字只保存在本机 `/vol1/@appdata/fn-audiolog`，不会上传云端。
- 只有触发「总结」时，才会把对应时段的转写文字发送到**你自己填写的** OpenAI 兼容接口。
- 应用不监听公网端口：通过飞牛统一网关 `/app/fn-audiolog` 访问，复用 NAS 登录态。
- 卸载应用会清理应用数据；如需保留总结，请留在共享目录 `summaries` 中。

## 架构

```
fn-audiolog (FPK)
├── manifest                  应用元信息
├── cmd/                      生命周期脚本（install / upgrade / uninstall / main）
├── config/                   资源声明（docker-project、data-share）
├── wizard/                   安装向导（运行模式：runc / nvidia）
└── app/
    ├── ui/                   应用中心入口（iframe，统一网关 /app/fn-audiolog）
    ├── docker/docker-compose.yaml
    └── server/               后端源码 + Dockerfile（CPU 版）+ Dockerfile.cuda（CUDA 版）
```

镜像（公开）：

```text
ghcr.io/doouci/fn-audiolog:runc-0.3.0      CPU 通用版（x86_64 + AVX2）
ghcr.io/doouci/fn-audiolog:nvidia-0.3.0    NVIDIA CUDA 加速版
```

容器以 Unix Socket（`/app/target/app.sock`）注册到飞牛统一网关；`runtime_mode` 同时决定使用哪个镜像与容器 runtime。

## 本地开发与构建

```bash
# 打包（本地调试用无签名包）
fnpack build --nosign

# 构建镜像
docker build -f app/server/Dockerfile      -t ghcr.io/doouci/fn-audiolog:runc-0.3.0   app/server
docker build -f app/server/Dockerfile.cuda -t ghcr.io/doouci/fn-audiolog:nvidia-0.3.0 app/server
```

模型下载在应用「模型」页完成（ModelScope / hf-mirror 多源回退），不随镜像分发。

## 第三方组件

- [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR)（阿里通义千问）、qwen-asr
- [OpenVINO](https://github.com/openvinotoolkit/openvino)（Intel）
- [NVIDIA NeMo](https://github.com/NVIDIA/NeMo) Sortformer
- [whisperlivekit](https://github.com/QuentinFuxa/WhisperLiveKit)、[FunASR](https://github.com/modelscope/FunASR) / SenseVoice
- [Silero VAD](https://github.com/snakers4/silero-vad)、PyTorch、FFmpeg、ALSA

以上组件遵循各自的开源许可，本仓库仅包含应用自身代码。

## License

[MIT](LICENSE)
