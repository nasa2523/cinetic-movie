"""Download or resume the official local model using the local environment."""
import time
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "models" / "Wan2.1-T2V-1.3B-Diffusers"

for attempt in range(1, 11):
    try:
        print(f"Downloading Wan 2.1, attempt {attempt}/10", flush=True)
        snapshot_download(
            "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
            local_dir=str(DEST),
            allow_patterns=["model_index.json", "scheduler/*", "text_encoder/*",
                            "tokenizer/*", "transformer/*", "vae/*"],
            max_workers=2,
        )
        print("Model download complete.", flush=True)
        break
    except Exception as exc:
        print(f"Download interrupted: {exc}", flush=True)
        if attempt == 10:
            raise
        time.sleep(10)
