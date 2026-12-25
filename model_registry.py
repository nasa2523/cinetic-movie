"""Local references to compatible Diffusers model directories."""
import json
import os
import threading
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REGISTRY = ROOT / "model_registry.json"
DEFAULT = Path(os.environ.get("WAN_MODEL_DIR", ROOT / "models" / "Wan2.1-T2V-1.3B-Diffusers")).resolve()
_lock = threading.Lock()


def read_models():
    with _lock:
        extra = json.loads(REGISTRY.read_text(encoding="utf-8")) if REGISTRY.exists() else []
    return [{"id": "default", "name": "Wan 2.1 1.3B（默认）", "path": str(DEFAULT)}] + extra


def find_model(model_id):
    return next((item for item in read_models() if item["id"] == model_id), None)


def validate_model(path):
    path = Path(path).expanduser().resolve()
    try:
        index = json.loads((path / "model_index.json").read_text(encoding="utf-8"))
        transformer = json.loads((path / "transformer" / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError("请选择包含 model_index.json 和 transformer/config.json 的模型根目录。") from exc
    expected = {"_class_name": "WanTransformer3DModel", "num_layers": 30,
                "num_attention_heads": 12, "attention_head_dim": 128,
                "in_channels": 16, "out_channels": 16, "text_dim": 4096}
    if index.get("_class_name") != "WanPipeline" or any(transformer.get(k) != v for k, v in expected.items()):
        raise ValueError("当前仅支持 Wan 2.1 T2V 1.3B 的 Diffusers 格式目录。")
    return path


def add_model(path, name):
    path = validate_model(path)
    name = str(name or path.name).strip()[:80]
    if not name:
        raise ValueError("模型名称不能为空。")
    with _lock:
        extra = json.loads(REGISTRY.read_text(encoding="utf-8")) if REGISTRY.exists() else []
        if any(Path(item["path"]) == path for item in extra) or path == DEFAULT:
            raise ValueError("这个模型目录已经导入。")
        item = {"id": uuid.uuid4().hex, "name": name, "path": str(path)}
        extra.append(item)
        temporary = REGISTRY.with_suffix(".tmp")
        temporary.write_text(json.dumps(extra, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(REGISTRY)
    return item
