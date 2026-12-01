import os
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from voice_studio import app as studio


class NanoStartupTests(unittest.TestCase):
    def test_startup_preloads_on_gpu_executor_while_health_stays_available(self):
        with tempfile.TemporaryDirectory() as directory, ThreadPoolExecutor(max_workers=1) as worker:
            store = studio.VoiceStore(Path(directory))
            runtime = Mock()
            runtime.snapshot.return_value = {"state": "loading", "message": "Loading Nano"}
            started, release = threading.Event(), threading.Event()

            def preload(*args):
                self.assertIsNone(studio.backend_session.client)
                started.set()
                if not release.wait(5):
                    raise RuntimeError("test release timeout")

            runtime.preload.side_effect = preload
            with patch.dict(os.environ, {"VOICE_STUDIO_NANO_PRELOAD": "1"}), \
                    patch.object(studio, "store", store), patch.object(studio, "executor", worker), \
                    patch.object(studio, "jobs", {}), patch.object(studio, "_srt_service", None), \
                    patch.object(studio, "nano_available", return_value=True), \
                    patch.object(studio, "get_nano_runtime", return_value=runtime), \
                    patch.object(studio, "current_nano_runtime", return_value=runtime), \
                    patch.object(studio, "_nano_prepare_future", None), patch.object(studio, "_nano_prepare_pending", None), \
                    patch.object(studio, "_nano_prepare_completed_key", None), \
                    patch.object(studio, "_nano_stopping", threading.Event()):
                try:
                    with TestClient(studio.app) as client:
                        self.assertTrue(started.wait(3))
                        self.assertFalse(release.is_set())
                        self.assertEqual(client.get("/api/health").status_code, 200)
                        self.assertEqual(client.get("/api/srt/config").json()["model_preparation"]["state"], "loading")
                        release.set()
                        future = studio._nano_prepare_future
                        if future is not None:
                            future.result(timeout=3)
                    runtime.preload.assert_called_once()
                    self.assertIsNone(runtime.preload.call_args.args[0])
                    runtime.close.assert_called_once()
                finally:
                    release.set()

    def test_startup_can_disable_preload(self):
        with patch.dict(os.environ, {"VOICE_STUDIO_NANO_PRELOAD": "0"}), \
                patch.object(studio, "schedule_nano_preparation") as prepare, \
                patch.object(studio, "current_nano_runtime", return_value=None), \
                patch.object(studio, "_nano_stopping", threading.Event()):
            with TestClient(studio.app) as client:
                self.assertEqual(client.get("/api/health").status_code, 200)
            prepare.assert_not_called()


if __name__ == "__main__":
    unittest.main()
