"""Run in the optional local inference environment."""
import argparse
import faulthandler
import functools
import os
import math
import subprocess
import time
from pathlib import Path


def decode_preview(pipeline, latents):
    import torch

    z = latents[:, :, :1].float()
    z = torch.nn.functional.interpolate(
        z, size=(1, max(8, z.shape[3] // 2), max(8, z.shape[4] // 2)),
        mode="trilinear", align_corners=False)
    mean = torch.tensor(pipeline.vae.config.latents_mean, device=z.device, dtype=z.dtype).view(1, -1, 1, 1, 1)
    std = torch.tensor(pipeline.vae.config.latents_std, device=z.device, dtype=z.dtype).view(1, -1, 1, 1, 1)
    decoded = pipeline.vae.decode((z * std + mean).to(pipeline.vae.dtype), return_dict=False)[0]
    return pipeline.video_processor.postprocess_video(decoded.detach(), output_type="pil")[0][0]


def main():
    faulthandler.enable()
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--duration", type=int, required=True)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--portrait", action="store_true")
    args = parser.parse_args()

    print("Loading CUDA runtime", flush=True)
    import torch
    if os.name == "nt":
        import safetensors
        import safetensors.torch
        # Avoid memory-mapped reads of multi-gigabyte shards on Windows.
        safetensors.safe_open = functools.partial(safetensors.safe_open, backend="pread")
        safetensors.torch.load_file = functools.partial(safetensors.torch.load_file, backend="pread")
    from diffusers import AutoencoderKLWan, WanPipeline
    from transformers import UMT5EncoderModel

    if not torch.cuda.is_available():
        raise RuntimeError("本地模式需要可用的 NVIDIA CUDA GPU 和 CUDA 版 PyTorch。")
    model = str(Path(args.model).resolve())
    folder = Path(args.output).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    print("Loading VAE", flush=True)
    vae = AutoencoderKLWan.from_pretrained(model, subfolder="vae", torch_dtype=torch.float32,
                                         local_files_only=True)
    encoder_dir = Path(model) / "text_encoder_bf16"
    encoder = None
    if (encoder_dir / "model.safetensors.index.json").is_file():
        print("Loading BF16 text encoder", flush=True)
        encoder = UMT5EncoderModel.from_pretrained(str(encoder_dir), torch_dtype=torch.bfloat16,
                                                  low_cpu_mem_usage=True, local_files_only=True)
    print("Loading Wan pipeline", flush=True)
    extra = {"text_encoder": encoder} if encoder is not None else {}
    pipe = WanPipeline.from_pretrained(model, vae=vae, **extra, torch_dtype=torch.bfloat16,
                                       local_files_only=True, low_cpu_mem_usage=True)
    print("Enabling CPU offload", flush=True)
    pipe.enable_sequential_cpu_offload()
    width, height = (480, 832) if args.portrait else (832, 480)
    remaining = args.duration
    segment = 0
    preview_enabled = True

    def publish_preview(image):
        temporary = folder / "preview.tmp"
        image.convert("RGB").save(temporary, format="JPEG", quality=85)
        temporary.replace(folder / "preview.jpg")
        print(f"PREVIEW {time.time_ns()}", flush=True)

    def preview_latent(pipeline, latents):
        # Decode a reduced first frame of the current denoising result.
        publish_preview(decode_preview(pipeline, latents))

    while remaining:
        print("Running diffusion", flush=True)
        print("PHASE generating", flush=True)
        seconds = min(4, remaining)
        frames = 4 * math.ceil((seconds * 16 - 1) / 4) + 1
        def on_step(pipeline, step, timestep, kwargs):
            nonlocal preview_enabled
            progress = int(100 * (args.duration - remaining + seconds * (step + 1) / args.steps) / args.duration)
            print(f"PROGRESS {min(99, progress)}", flush=True)
            if preview_enabled and step in {min(4, args.steps - 1), args.steps // 2, args.steps - 1}:
                try:
                    preview_latent(pipeline, kwargs["latents"])
                except Exception as exc:
                    print(f"Preview unavailable: {exc}", flush=True)
                    preview_enabled = False
            if step == args.steps - 1:
                print("PHASE decoding", flush=True)
            return kwargs
        with torch.inference_mode():
            images = pipe(prompt=args.prompt, height=height, width=width, num_frames=frames,
                          num_inference_steps=args.steps, guidance_scale=6.0,
                          output_type="pil",
                          callback_on_step_end=on_step).frames[0]
        target = folder / f"part{segment:02}.mp4"
        if images:
            publish_preview(images[len(images) // 2])
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
               "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", "16", "-i", "pipe:0",
               "-t", str(seconds), "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", str(target)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            try:
                for frame in images:
                    proc.stdin.write(frame.convert("RGB").tobytes())
            finally:
                proc.stdin.close()
            if proc.wait():
                raise RuntimeError("FFmpeg 编码失败")
        del images
        remaining -= seconds
        segment += 1
    (folder / "parts.txt").write_text("".join(f"file 'part{i:02}.mp4'\n" for i in range(segment)), encoding="utf-8")


if __name__ == "__main__":
    main()
