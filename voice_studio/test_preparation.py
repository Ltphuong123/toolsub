import threading
import unittest

from voxcpm.utils.preparation import ModelPreparation, serialized_inference


class PreparationTests(unittest.TestCase):
    def test_background_preparation_and_first_request_share_one_inference_lock(self):
        started, release, finished = threading.Event(), threading.Event(), threading.Event()
        order = []

        class Demo:
            preparation = ModelPreparation()

            @serialized_inference
            def generate(self):
                order.append("generate")
                finished.set()

        demo = Demo()

        def prepare():
            order.append("prepare")
            demo.preparation.update("warming", "Preparing graph")
            started.set()
            if not release.wait(5):
                raise RuntimeError("test timed out")
            order.append("ready")

        self.assertTrue(demo.preparation.start(prepare))
        self.assertTrue(started.wait(2))
        self.assertFalse(demo.preparation.start(prepare))
        request = threading.Thread(target=demo.generate)
        request.start()
        try:
            self.assertFalse(finished.wait(.05))
            self.assertEqual(demo.preparation.status()["state"], "warming")
        finally:
            release.set()
            request.join(3)
            demo.preparation._thread.join(3)
        self.assertEqual(order, ["prepare", "ready", "generate"])
        self.assertEqual(demo.preparation.status()["state"], "ready")

    def test_preload_failure_does_not_block_normal_request_retry(self):
        preparation = ModelPreparation()

        def fail():
            raise RuntimeError("VRAM")

        with self.assertLogs("voxcpm.utils.preparation", level="ERROR"):
            preparation.start(fail)
            preparation._thread.join(3)
        self.assertEqual(preparation.status()["state"], "error")
        self.assertIn("VRAM", preparation.status()["message"])
        self.assertTrue(preparation.inference_lock.acquire(timeout=1))
        preparation.inference_lock.release()
