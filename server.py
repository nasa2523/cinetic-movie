import base64
from collections import deque
import io
import importlib.util
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from PIL import Image
import model_registry

ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "static"
OUTPUT = ROOT / "renders"
QUEUE_DIR = ROOT / ".queue"
JOBS = {}
LOCK = threading.Lock()
LOCAL_LOCK = threading.Lock()
QUEUE_CONDITION = threading.Condition(LOCK)
PENDING = deque()
QUEUE_ORDER = []
QUEUE_ACTIVE = None
QUEUE_THREAD = None
BATCH_JOBS = []
LAST_COMPLETION = None
MODEL = Path(os.environ.get("WAN_MODEL_DIR", ROOT / "models" / "Wan2.1-T2V-1.3B-Diffusers")).resolve()
DEFAULT_LOCAL_PYTHON = ROOT / ".venv-local" / "Scripts" / "python.exe"
if not DEFAULT_LOCAL_PYTHON.exists():
    DEFAULT_LOCAL_PYTHON = ROOT / ".venv-local" / "bin" / "python"
LOCAL_PYTHON = os.environ.get("WAN_PYTHON", str(DEFAULT_LOCAL_PYTHON) if DEFAULT_LOCAL_PYTHON.exists() else sys.executable)
MOTION = {
    "auto": "",
    "push": "Camera slowly pushes in.",
    "pull": "Camera slowly pulls back.",
    "drift": "Camera drifts gently with subtle natural movement.",
}


def update(job, **values):
    with LOCK:
        JOBS[job].update(values)


def save_queue_job(job, data=None, state=None):
    QUEUE_DIR.mkdir(exist_ok=True)
    record = {"state": state if state is not None else JOBS[job], "data": data}
    temporary = QUEUE_DIR / (job + ".tmp")
    temporary.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    temporary.replace(QUEUE_DIR / (job + ".json"))


def restore_queue():
    if not QUEUE_DIR.exists():
        return
    for file in QUEUE_DIR.glob("*.json"):
        if not re.fullmatch(r"[a-f0-9]{32}", file.stem):
            continue
        try:
            record = json.loads(file.read_text(encoding="utf-8"))
            state, data = record["state"], record.get("data")
            job = file.stem
            if state["status"] == "running":
                state.update(status="error", error="服务重启时任务尚未完成，请重新提交。")
                save_queue_job(job, state=state)
            JOBS[job] = state
            QUEUE_ORDER.append(job)
            if state["status"] == "queued" and data:
                PENDING.append((job, data))
                BATCH_JOBS.append(job)
        except (OSError, ValueError, KeyError, TypeError):
            continue
    QUEUE_ORDER.sort(key=lambda job: JOBS[job].get("created", 0))
    ordered = sorted(PENDING, key=lambda entry: JOBS[entry[0]].get("created", 0))
    PENDING.clear()
    PENDING.extend(ordered)


def start_queue_worker():
    global QUEUE_THREAD
    with QUEUE_CONDITION:
        if QUEUE_THREAD is None or not QUEUE_THREAD.is_alive():
            QUEUE_THREAD = threading.Thread(target=queue_worker, daemon=True)
            QUEUE_THREAD.start()
        QUEUE_CONDITION.notify_all()


def notify_queue_complete(summary):
    if os.name != "nt" or importlib.util.find_spec("tkinter") is None:
        return False
    try:
        subprocess.Popen(
            [sys.executable, str(ROOT / "queue_notice.py"), str(summary["done"]),
             str(summary["error"]), str(summary["cancelled"])],
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except OSError:
        return False


def queue_worker(stop_event=None):
    global QUEUE_ACTIVE, LAST_COMPLETION
    while True:
        with QUEUE_CONDITION:
            while not PENDING and not BATCH_JOBS:
                if stop_event and stop_event.is_set():
                    return
                QUEUE_CONDITION.wait()
            entry = PENDING.popleft() if PENDING else None
            QUEUE_ACTIVE = entry[0] if entry else None
        if entry:
            job, data = entry
            try:
                with QUEUE_CONDITION:
                    # Never automatically repeat an interrupted cloud request.
                    saved = dict(JOBS[job], status="running")
                    save_queue_job(job, state=saved)
                render(job, data)
            except Exception as exc:
                update(job, status="error", error=str(exc))
            try:
                with QUEUE_CONDITION:
                    save_queue_job(job)
            except OSError as exc:
                print(f"Queue history could not be saved: {exc}", file=sys.stderr, flush=True)
            del data
        del entry
        with QUEUE_CONDITION:
            QUEUE_ACTIVE = None
            if PENDING:
                continue
            # Group submissions made close together into one completion notice.
            deadline = time.monotonic() + 2
            while not PENDING and time.monotonic() < deadline:
                QUEUE_CONDITION.wait(timeout=deadline - time.monotonic())
            if PENDING:
                continue
            if not BATCH_JOBS:
                continue
            summary = {status: sum(JOBS[j]["status"] == status for j in BATCH_JOBS)
                       for status in ("done", "error", "cancelled")}
            BATCH_JOBS.clear()
            summary["id"] = uuid.uuid4().hex
            summary["native_notice"] = os.name == "nt"
            LAST_COMPLETION = summary
        native = notify_queue_complete(summary)
        with QUEUE_CONDITION:
            if LAST_COMPLETION is summary:
                summary["native_notice"] = native


def enqueue_job(data):
    job = uuid.uuid4().hex
    with QUEUE_CONDITION:
        state = {"status": "queued", "progress": 0,
                     "title": data["prompt"].strip().replace("\n", " ")[:80],
                     "provider": data["provider"], "duration": data["duration"],
                     "created": time.time()}
        save_queue_job(job, data, state)
        JOBS[job] = state
        PENDING.append((job, data))
        QUEUE_ORDER.append(job)
        BATCH_JOBS.append(job)
    start_queue_worker()
    return job


def cancel_queued(job):
    with QUEUE_CONDITION:
        for entry in PENDING:
            if entry[0] == job:
                cancelled = dict(JOBS[job], status="cancelled")
                save_queue_job(job, state=cancelled)
                PENDING.remove(entry)
                JOBS[job] = cancelled
                QUEUE_CONDITION.notify_all()
                return True
    return False


def queue_snapshot():
    with QUEUE_CONDITION:
        return {"jobs": [dict(JOBS[job], id=job) for job in reversed(QUEUE_ORDER)],
                "active": QUEUE_ACTIVE, "waiting": len(PENDING),
                "last_completion": dict(LAST_COMPLETION) if LAST_COMPLETION else None}


def local_dependencies():
    try:
        probe = ("import importlib.util; "
                 "print(all(importlib.util.find_spec(x) is not None "
                 "for x in ('torch','diffusers','transformers','accelerate')))")
        result = subprocess.run([LOCAL_PYTHON, "-c", probe], capture_output=True, text=True,
                                timeout=15, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return result.returncode == 0 and result.stdout.strip() == "True"
    except (OSError, subprocess.TimeoutExpired):
        return False


def model_ready(model=MODEL):
    if not (model / "model_index.json").is_file():
        return False
    for component in ("text_encoder", "transformer", "vae"):
        directory = model / component
        if not (directory / "config.json").is_file() or not list(directory.glob("*.safetensors")):
            return False
        for index in directory.glob("*.safetensors.index.json"):
            try:
                shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
                if not shards or not all((directory / name).is_file() for name in shards):
                    return False
            except (ValueError, OSError, KeyError):
                return False
    return (model / "tokenizer").is_dir() and (model / "scheduler" / "scheduler_config.json").is_file()


def encoder_ready(model=MODEL):
    if os.name != "nt":
        return True
    directory = model / "text_encoder_bf16"
    try:
        index = json.loads((directory / "model.safetensors.index.json").read_text(encoding="utf-8"))
        shards = set(index["weight_map"].values())
        return (directory / "config.json").is_file() and bool(shards) and all(
            (directory / name).is_file() for name in shards)
    except (OSError, ValueError, KeyError):
        return False


def render_local(job, data):
    LOCAL_LOCK.acquire()
    try:
        folder = OUTPUT / job
        folder.mkdir(parents=True)
        prompt = data["prompt"].strip()
        if MOTION[data["motion"]]:
            prompt += "\n" + MOTION[data["motion"]]
        update(job, status="loading", progress=0)
        cmd = [LOCAL_PYTHON, "-u", str(ROOT / "local_worker.py"), "--model", str(data.get("_model_path", MODEL)),
               "--output", str(folder), "--prompt", prompt, "--duration", str(data["duration"])]
        if data["format"] == "portrait480":
            cmd.append("--portrait")
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   PYTHONIOENCODING="utf-8")
        env.setdefault("OMP_NUM_THREADS", "2")
        env.setdefault("MKL_NUM_THREADS", "2")
        env["TQDM_DISABLE"] = "1"
        messages = []
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace", env=env,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as proc:
            for line in proc.stdout:
                line = line.strip()
                if line.startswith("PROGRESS "):
                    try:
                        progress = int(line.split()[1])
                        update(job, status="decoding" if progress >= 99 else "generating", progress=progress)
                    except (ValueError, IndexError):
                        pass
                elif line.startswith("PREVIEW "):
                    update(job, preview_version=line.split(maxsplit=1)[1])
                elif line == "PHASE decoding":
                    update(job, status="decoding")
                elif line == "PHASE generating":
                    update(job, status="generating")
                elif line:
                    messages = (messages + [line])[-12:]
            if proc.wait():
                raise RuntimeError("本地模型运行失败。请检查 CUDA、依赖及显存。\n" + "\n".join(messages))
        update(job, status="encoding", progress=98)
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                        "-f", "concat", "-safe", "0", "-i", "parts.txt",
                        "-vf", f"fps={data['fps']}", "-c:v", "libx264", "-preset", "veryfast",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", "film.mp4"],
                       cwd=folder, check=True, capture_output=True,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        update(job, status="done", progress=100, url=f"/renders/{job}/film.mp4")
    except Exception as exc:
        update(job, status="error", error=str(exc))
    finally:
        LOCAL_LOCK.release()


def prepare_model(job, model):
    if not LOCAL_LOCK.acquire(blocking=False):
        update(job, status="error", error="本地生成或模型准备正在运行。")
        return
    try:
        update(job, status="preparing", progress=0)
        cmd = [LOCAL_PYTHON, "-u", str(ROOT / "prepare_bf16.py"), "--model", str(model)]
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        env.setdefault("OMP_NUM_THREADS", "2")
        messages = []
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              encoding="utf-8", errors="replace", env=env,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as proc:
            for line in proc.stdout:
                if line.startswith("PROGRESS "):
                    update(job, progress=int(line.split()[1]))
                elif line.strip():
                    messages = (messages + [line.strip()])[-8:]
            if proc.wait():
                raise RuntimeError("BF16 准备失败。\n" + "\n".join(messages))
        update(job, status="done", progress=100)
    except Exception as exc:
        update(job, status="error", error=str(exc))
    finally:
        LOCAL_LOCK.release()


def model_list():
    result = []
    for item in model_registry.read_models():
        path = Path(item["path"])
        files_ready = model_ready(path)
        prepared = files_ready and encoder_ready(path)
        result.append(dict(item, ready=prepared, needs_prepare=files_ready and not prepared))
    return result


def render(job, data):
    if data.get("provider") == "local":
        return render_local(job, data)
    return render_cloud(job, data)


def render_cloud(job, data):
    try:
        import fal_client

        folder = OUTPUT / job
        folder.mkdir(parents=True)
        prompt = data["prompt"].strip()
        motion = MOTION[data["motion"]]
        if motion:
            prompt += "\n" + motion
        resolution = "1080p" if data["format"] == "1080p" else "720p"
        arguments = {"prompt": prompt, "duration": data["duration"],
                     "resolution": resolution, "enable_safety_checker": True}
        if data.get("image"):
            update(job, status="uploading", progress=5)
            raw = base64.b64decode(data["image"], validate=True)
            with Image.open(io.BytesIO(raw)) as image:
                mime = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp"}.get(image.format)
                if not mime:
                    raise ValueError("仅支持 JPG、PNG、WebP 图片")
                image.verify()
            arguments["image_url"] = fal_client.upload(raw, mime)
            endpoint = "fal-ai/wan/v2.7/image-to-video"
        else:
            endpoint = "fal-ai/wan/v2.7/text-to-video"
            arguments["aspect_ratio"] = "9:16" if data["format"] == "portrait" else "16:9"

        update(job, status="queued", progress=10)
        handle = fal_client.submit(endpoint, arguments=arguments)
        update(job, status="queued", request_id=handle.request_id)
        for event in handle.iter_events():
            name = type(event).__name__
            if name == "InProgress":
                update(job, status="generating", progress=40)
        result = handle.get()
        url = result["video"]["url"]
        update(job, status="downloading", progress=85)
        original = folder / "original.mp4"
        urllib.request.urlretrieve(url, original)
        update(job, status="encoding", progress=92)
        # The model controls its native frame rate. Resample the delivered file.
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(original),
               "-vf", f"fps={data['fps']}", "-c:v", "libx264", "-preset", "veryfast",
               "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac",
               "-movflags", "+faststart", str(folder / "film.mp4")]
        subprocess.run(cmd, check=True, capture_output=True,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        update(job, status="done", progress=100, url=f"/renders/{job}/film.mp4")
    except Exception as exc:
        update(job, status="error", error=str(exc))


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(STATIC), **kwargs)

    def reply(self, code, data):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def translate_path(self, path):
        clean = urlparse(path).path
        if re.fullmatch(r"/renders/[a-f0-9]{32}/film\.mp4", clean):
            return str(ROOT / clean.lstrip("/"))
        return super().translate_path(path)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/queue":
            return self.reply(200, queue_snapshot())
        preview = re.fullmatch(r"/api/jobs/([a-f0-9]{32})/preview", path)
        if preview:
            job = preview.group(1)
            with LOCK:
                exists = job in JOBS and bool(JOBS[job].get("preview_version"))
            if not exists:
                return self.reply(404, {"error": "预览尚未生成"})
            try:
                image = (OUTPUT / job / "preview.jpg").read_bytes()
            except OSError:
                return self.reply(404, {"error": "预览暂不可用"})
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(image)))
            self.end_headers()
            self.wfile.write(image)
            return
        if path == "/api/models":
            return self.reply(200, {"models": model_list()})
        if path == "/api/config":
            return self.reply(200, {"configured": bool(os.environ.get("FAL_KEY")),
                                    "ffmpeg": bool(shutil.which("ffmpeg")),
                                    "sdk": importlib.util.find_spec("fal_client") is not None,
                                    "local_model": model_ready() and encoder_ready(),
                                    "local_dependencies": local_dependencies()})
        if path.startswith("/api/jobs/"):
            with LOCK:
                state = dict(JOBS[path.rsplit("/", 1)[-1]]) if path.rsplit("/", 1)[-1] in JOBS else None
            return self.reply(200 if state else 404, state or {"error": "任务不存在"})
        return super().do_GET()

    def model_action(self):
        try:
            if self.path == "/api/models/browse":
                result = subprocess.run([sys.executable, str(ROOT / "select_model_folder.py")],
                                        capture_output=True, text=True, encoding="utf-8", timeout=300,
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                if result.returncode:
                    raise ValueError("无法打开文件夹选择器，请手动输入模型目录路径。")
                return self.reply(200, json.loads(result.stdout))
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 16384:
                raise ValueError("模型信息为空或过长。")
            data = json.loads(self.rfile.read(size))
            if self.path == "/api/models/import":
                if not isinstance(data.get("path"), str) or not data["path"].strip():
                    raise ValueError("请选择模型目录。")
                item = model_registry.add_model(data["path"].strip(), data.get("name"))
                return self.reply(201, item)
            if self.path == "/api/models/prepare":
                item = model_registry.find_model(data.get("id"))
                if not item or not model_ready(Path(item["path"])):
                    raise ValueError("模型目录不存在或文件不完整。")
                if encoder_ready(Path(item["path"])):
                    raise ValueError("该模型已准备完成。")
                job = uuid.uuid4().hex
                with LOCK:
                    JOBS[job] = {"status": "preparing", "progress": 0}
                threading.Thread(target=prepare_model, args=(job, Path(item["path"])), daemon=True).start()
                return self.reply(202, {"id": job})
            return self.reply(404, {"error": "路径不存在"})
        except (ValueError, TypeError, KeyError, OSError, subprocess.TimeoutExpired) as exc:
            return self.reply(400, {"error": str(exc)})

    def do_POST(self):
        cancel = re.fullmatch(r"/api/queue/([a-f0-9]{32})/cancel", self.path)
        if cancel:
            try:
                if cancel_queued(cancel.group(1)):
                    return self.reply(200, {"ok": True})
                return self.reply(409, {"error": "仅能取消等待中的任务。"})
            except OSError as exc:
                return self.reply(500, {"error": str(exc)})
        if self.path.startswith("/api/models/"):
            return self.model_action()
        if self.path != "/api/generate":
            return self.reply(404, {"error": "路径不存在"})
        try:
            if not shutil.which("ffmpeg"):
                raise ValueError("未找到 FFmpeg，请安装后重试。")
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 18 * 1024 * 1024:
                raise ValueError("请求过大或为空")
            data = json.loads(self.rfile.read(size))
            if not isinstance(data.get("prompt"), str) or not 1 <= len(data["prompt"].strip()) <= 4800:
                raise ValueError("请输入 1–4800 字的提示词")
            if data.get("duration") not in (4, 6, 8, 10, 15) or data.get("fps") not in (24, 30, 60):
                raise ValueError("时长或帧率无效")
            provider = data.get("provider", "cloud")
            if provider not in ("local", "cloud"):
                raise ValueError("生成模式无效")
            data["provider"] = provider
            formats = ("480p", "portrait480") if provider == "local" else ("720p", "1080p", "portrait")
            if data.get("format") not in formats or data.get("motion") not in MOTION:
                raise ValueError("画幅或运镜无效")
            if provider == "local":
                if data.get("image"):
                    raise ValueError("Wan 2.1 1.3B 仅支持文生视频。图片生成请切换至云端模式。")
                item = model_registry.find_model(data.get("model_id", "default"))
                if not item:
                    raise ValueError("请选择已导入的模型。")
                model = Path(item["path"])
                model_registry.validate_model(model)
                if not model_ready(model):
                    raise ValueError("本地模型尚未下载完整，请按 README 下载模型权重。")
                if not encoder_ready(model):
                    raise ValueError("请先运行 prepare_bf16.py 创建 Windows BF16 编码器。")
                data["_model_path"] = str(model)
            else:
                if not os.environ.get("FAL_KEY"):
                    raise ValueError("请先设置 FAL_KEY 并重启服务。")
                if importlib.util.find_spec("fal_client") is None:
                    raise ValueError("请先运行 python -m pip install -r requirements.txt。")
            job = enqueue_job(data)
            self.reply(202, {"id": job})
        except (ValueError, TypeError, KeyError, OSError) as exc:
            self.reply(400, {"error": str(exc)})


class StudioServer(ThreadingHTTPServer):
    allow_reuse_address = False

    def server_bind(self):
        if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


if __name__ == "__main__":
    OUTPUT.mkdir(exist_ok=True)
    port = int(os.environ.get("PORT", "8765"))
    try:
        httpd = StudioServer(("127.0.0.1", port), Handler)
    except OSError as exc:
        print(f"无法启动工作台，端口 {port} 可能已被占用。请关闭旧工作台后重试。\n{exc}", file=sys.stderr)
        sys.exit(1)
    restore_queue()
    if PENDING:
        start_queue_worker()
    print(f"Cinetic Studio: http://127.0.0.1:{port}", flush=True)
    if "--open" in sys.argv:
        threading.Timer(0.5, webbrowser.open, args=(f"http://127.0.0.1:{port}",)).start()
    httpd.serve_forever()
