import base64
import io
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image
import server


class GenerationTests(unittest.TestCase):
    def test_local_worker_and_export(self):
        class Process:
            stdout = iter(["PROGRESS 50\n", "PROGRESS 99\n"])
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass
            def wait(self):
                return 0

        with tempfile.TemporaryDirectory() as tmp:
            job = "b" * 32
            server.JOBS[job] = {}
            with patch.object(server, "OUTPUT", Path(tmp)), \
                 patch.object(server.subprocess, "Popen", return_value=Process()) as launch, \
                 patch.object(server.subprocess, "run") as encode:
                server.render(job, dict(provider="local", prompt="A mountain at sunset",
                                        duration=4, fps=24, format="480p", motion="auto"))
            self.assertEqual(server.JOBS.pop(job)["status"], "done")
            self.assertIn("local_worker.py", " ".join(launch.call_args.args[0]))
            self.assertEqual(encode.call_args.args[0][0], "ffmpeg")

    def test_text_and_image_routes(self):
        for with_image in (False, True):
            with self.subTest(with_image=with_image), tempfile.TemporaryDirectory() as tmp:
                calls = []
                handle = types.SimpleNamespace(
                    request_id="example", iter_events=lambda: iter(()),
                    get=lambda: {"video": {"url": "https://example.invalid/video.mp4"}})
                def submit(endpoint, arguments):
                    calls.append((endpoint, arguments))
                    return handle
                sdk = types.SimpleNamespace(submit=submit, upload=lambda raw, mime: "https://example.invalid/image")
                payload = dict(prompt="A person beside an old radio", duration=6, fps=24,
                               format="720p", motion="auto")
                if with_image:
                    buf = io.BytesIO()
                    Image.new("RGB", (32, 32)).save(buf, format="PNG")
                    payload["image"] = base64.b64encode(buf.getvalue()).decode()
                job = "a" * 32
                server.JOBS[job] = {}
                with patch.dict(sys.modules, {"fal_client": sdk}), patch.object(server, "OUTPUT", Path(tmp)), \
                     patch.object(server.urllib.request, "urlretrieve"), patch.object(server.subprocess, "run"):
                    server.render(job, payload)
                self.assertEqual(server.JOBS.pop(job)["status"], "done")
                endpoint, args = calls[0]
                self.assertEqual(args["prompt"], payload["prompt"])
                self.assertTrue(endpoint.endswith("image-to-video" if with_image else "text-to-video"))
                self.assertEqual("image_url" in args, with_image)


if __name__ == "__main__":
    unittest.main()
