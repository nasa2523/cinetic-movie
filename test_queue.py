import tempfile
import threading
import unittest
from collections import deque
from pathlib import Path
from unittest.mock import patch

import server


class QueueTests(unittest.TestCase):
    def test_sequential_batch_notice(self):
        stop = threading.Event()
        notified = threading.Event()
        order = []
        def render(job, data):
            order.append(data["prompt"])
            server.update(job, status="done", progress=100)
        def notify(summary):
            notified.set()
            return True
        with tempfile.TemporaryDirectory() as tmp, patch.multiple(
            server, QUEUE_DIR=Path(tmp), JOBS={}, PENDING=deque(), QUEUE_ORDER=[],
            BATCH_JOBS=[], QUEUE_ACTIVE=None, LAST_COMPLETION=None
        ), patch.object(server, "start_queue_worker"), patch.object(server, "render", render), \
             patch.object(server, "notify_queue_complete", notify):
            for name in ("First", "Second"):
                server.enqueue_job({"prompt": name, "provider": "local", "duration": 4})
            worker = threading.Thread(target=server.queue_worker, args=(stop,), daemon=True)
            worker.start()
            try:
                self.assertTrue(notified.wait(8))
                self.assertEqual(order, ["First", "Second"])
                self.assertEqual(server.LAST_COMPLETION["done"], 2)
            finally:
                stop.set()
                with server.QUEUE_CONDITION:
                    server.QUEUE_CONDITION.notify_all()
                worker.join(3)

    def test_enqueue_cancel_and_restore(self):
        with tempfile.TemporaryDirectory() as tmp, patch.multiple(
            server, QUEUE_DIR=Path(tmp), JOBS={}, PENDING=deque(), QUEUE_ORDER=[], BATCH_JOBS=[]
        ), patch.object(server, "start_queue_worker"):
            data = {"prompt": "Sunrise", "provider": "local", "duration": 4}
            first = server.enqueue_job(data)
            second = server.enqueue_job(dict(data, prompt="Night"))
            self.assertEqual([entry[0] for entry in server.PENDING], [first, second])
            self.assertTrue(server.cancel_queued(second))
            self.assertFalse(server.cancel_queued(second))
            server.JOBS.clear()
            server.PENDING.clear()
            server.QUEUE_ORDER.clear()
            server.BATCH_JOBS.clear()
            server.restore_queue()
            self.assertEqual([entry[0] for entry in server.PENDING], [first])
            self.assertEqual(server.JOBS[second]["status"], "cancelled")

    def test_interrupted_job_is_not_repeated(self):
        with tempfile.TemporaryDirectory() as tmp, patch.multiple(
            server, QUEUE_DIR=Path(tmp), JOBS={}, PENDING=deque(), QUEUE_ORDER=[], BATCH_JOBS=[]
        ):
            job = "a" * 32
            server.save_queue_job(job, state={"status": "running", "created": 1})
            server.restore_queue()
            self.assertEqual(server.JOBS[job]["status"], "error")
            self.assertFalse(server.PENDING)


if __name__ == "__main__":
    unittest.main()
