# Cinetic Studio · AI 电影工作台
输入提示词 点击生成即可使用 适合零基础的视频制作项目
支持两种生成模式，可在页面切换。

| 模式 | 功能 | 依赖 |
| --- | --- | --- |
| 本地 Wan 2.1 1.3B | 480p 文生视频，提示词指导场景 | NVIDIA CUDA、模型权重、PyTorch |
| 云端 fal.ai Wan 2.7 | 文生视频、上传图片作为首帧 | FAL_KEY，按服务商价格收费 |

提示词不会作为字幕叠加。Wan 2.1 1.3B 不支持图生视频。上传图片时请选云端模式。

## 任务队列

点击「加入生成队列」后可继续编辑并提交下一段。任务按提交顺序执行，点击队列条目可查看预览或下载成片。等待中的任务可以取消。全部任务处理结束后，Windows 桌面会弹出汇总窗口。

队列记录保存在项目的 `.queue/`。服务重启后恢复等待任务。重启时正在执行的任务标记为失败，需要手动重新提交，以免重复生成或收费。

## 生成中预览

本地模式会定期将当前去噪结果解码为低分辨率画面，显示在「画面预览」区域。每段完成后会更新为该段的画面。预览需要额外解码时间，早期画面可能模糊。云端接口只返回任务状态和最终视频。

## 导入已有模型

在本地模式的「本地模型」旁点击「导入」，选择或输入 Wan 2.1 T2V 1.3B Diffusers 模型根目录。工作台会保存目录引用，导入后可在下拉框切换。目录应包含 `model_index.json`、`transformer`、`text_encoder`、`tokenizer`、`vae` 和 `scheduler`。

Windows 下若提示准备 BF16 编码器，可在页面点击对应按钮。准备会在模型目录创建约 11 GB 的副本，原始权重保留。

## 启动工作台

需要 Python 3.10+ 和包含 libx264 的 FFmpeg，并将 `ffmpeg` 加入 PATH。

```powershell
python -m pip install -r requirements.txt
python server.py --open
```

打开 http://localhost:8765 。Windows 也可双击 `start.bat`。

## 配置本地模型

以下命令在项目目录运行，使用独立环境安装推理依赖。CUDA 版 PyTorch 应匹配显卡驱动，其他配置可参考 [PyTorch 安装页](https://pytorch.org/get-started/locally/)。

```powershell
python -m venv .venv-local
.\.venv-local\Scripts\python.exe -m pip install --upgrade pip
.\.venv-local\Scripts\python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
.\.venv-local\Scripts\python.exe -m pip install -r requirements-local.txt
.\.venv-local\Scripts\python.exe download_model.py
.\.venv-local\Scripts\python.exe prepare_bf16.py
```

下载约需 29 GB，BF16 编码器副本额外需要约 11 GB。下载脚本支持断线重试。完成后本地推理使用磁盘权重，运行时开启离线模式。重启工作台后选择本地模式。

默认检测项目内的 `.venv-local` 和 `models/Wan2.1-T2V-1.3B-Diffusers`。如使用其他位置，可设置 `WAN_PYTHON` 和 `WAN_MODEL_DIR` 环境变量。

本地使用 CPU 顺序卸载以降低显存压力。Windows 可运行 `./.venv-local/Scripts/python.exe prepare_bf16.py` 创建 BF16 文本编码器副本，降低加载内存压力。程序会自动使用该副本。RTX 4060 8GB 可能仍然遇到显存或内存不足，速度也可能较慢。建议先生成 4 秒测试。超过 4 秒的短片按最多 4 秒一段独立生成后拼接，段落之间可能有明显跳切。

## 配置云端

在 [fal.ai](https://fal.ai/dashboard/keys) 创建密钥，在启动服务的 PowerShell 中设置

```powershell
$env:FAL_KEY = "你的 API Key"
python server.py --open
```

云端模式会将提示词和所选图片发送到 fal.ai，可能产生费用。本地模式无需密钥。密钥环境变量仅在当前会话有效。

## 导出

视频保存在 `renders/<任务编号>/film.mp4`。输出帧率通过 FFmpeg 重采样，较高帧率可能包含重复帧。云端图生视频采用模型对输入图片画幅的处理方式。

## 参考

- [Wan 2.1 官方仓库](https://github.com/Wan-Video/Wan2.1)
- [Wan 2.1 Diffusers 权重](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers)
- [fal.ai 文生视频](https://fal.ai/models/fal-ai/wan/v2.7/text-to-video/api)
- [fal.ai 图生视频](https://fal.ai/models/fal-ai/wan/v2.7/image-to-video/api)
