"""Create a lower-memory copy of the UMT5 encoder for Windows inference."""
import json
import shutil
import argparse
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models" / "Wan2.1-T2V-1.3B-Diffusers"
SOURCE = MODEL / "text_encoder"
DEST = MODEL / "text_encoder_bf16"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(MODEL))
    args = parser.parse_args()
    model = Path(args.model).resolve()
    source_dir = model / "text_encoder"
    dest_dir = model / "text_encoder_bf16"
    dest_dir.mkdir(exist_ok=True)
    index_file = source_dir / "model.safetensors.index.json"
    if index_file.is_file():
        index = json.loads(index_file.read_text(encoding="utf-8"))
    else:
        files = sorted(source_dir.glob("*.safetensors"))
        if not files:
            raise ValueError("文本编码器权重不存在。")
        weight_map = {}
        for file in files:
            with safe_open(file, framework="pt", backend="pread") as source:
                weight_map.update({key: file.name for key in source.keys()})
        index = {"metadata": {}, "weight_map": weight_map}
    shards = sorted(set(index["weight_map"].values()))
    for i, name in enumerate(shards):
        target = dest_dir / name
        if target.exists():
            print("Already converted", name, flush=True)
            continue
        print("Converting", name, flush=True)
        tensors = {}
        with safe_open(source_dir / name, framework="pt", backend="pread") as source:
            for key in source.keys():
                tensor = source.get_tensor(key)
                tensors[key] = tensor.to(torch.bfloat16) if tensor.is_floating_point() else tensor
        temporary = target.with_suffix(".tmp")
        save_file(tensors, temporary, metadata={"format": "pt"})
        temporary.replace(target)
        del tensors
        print(f"PROGRESS {int(100 * (i + 1) / len(shards))}", flush=True)
    index.setdefault("metadata", {})["total_size"] = sum(p.stat().st_size for p in dest_dir.glob("*.safetensors"))
    (dest_dir / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    shutil.copy2(source_dir / "config.json", dest_dir / "config.json")
    print("BF16 encoder ready.", flush=True)


if __name__ == "__main__":
    main()
