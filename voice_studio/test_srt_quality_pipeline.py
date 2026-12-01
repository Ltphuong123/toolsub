"""Single-take SRT regression tests, including settings from older clients."""
from contextlib import contextmanager
import tempfile
from pathlib import Path
import unittest
from unittest.mock import Mock

import numpy as np
import soundfile as sf

from voice_studio.srt_jobs import SrtService
from voice_studio.test_srt_jobs import ManualExecutor


class SingleTakePipelineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / ".runtime")
        self.addCleanup(self.temporary.cleanup)
        self.folder = Path(self.temporary.name)
        self.executor = ManualExecutor()
        self.base = (.1 * np.sin(2 * np.pi * 220 * np.arange(72000) / 48000)).astype(np.float32)
        self.backend = Mock()
        self.backend.iter_synthesize.side_effect = lambda texts, voice, settings: iter([(self.base.copy(), 48000) for _ in texts])
        self.backend.synthesize_variant.side_effect = AssertionError("No extra takes are allowed")

        @contextmanager
        def prepare(*args):
            yield self.backend.iter_synthesize

        self.service = SrtService(self.folder / "state", self.executor,
                                  lambda _: {"id": "a" * 32, "name": "Original voice"},
                                  output_directory=self.folder / "exports", prepare_run=prepare)

    def test_missing_disabled_or_enabled_legacy_option_all_generate_one_take(self):
        source = b"1\n00:00:00,250 --> 00:00:01,250\nXin chao\n"
        for legacy in (None, False, True):
            with self.subTest(legacy=legacy):
                row = self.service.add_file("single.srt", source)
                settings = {"voice_id": "a" * 32, "read_mode": "faithful", "seed": 42,
                            "file_ids": [row["id"]]}
                if legacy is not None:
                    settings["quality_retries"] = legacy
                created = self.service.create_run(settings)
                self.executor.run_next()
                run = self.service.get_run(created["id"])
                self.assertEqual(run["status"], "completed", run)
                self.assertEqual(run["current"], 1)
                self.assertNotIn("quality_retries", run["settings"])
                result = next(r for r in self.service.history() if r["run_id"] == run["id"])
                self.assertNotIn("quality_attempts", result)
                self.assertNotIn("quality", result["timings"])
                self.assertAlmostEqual(result["max_tempo"], 1.5, places=3)
                self.assertEqual(result["sped_up_cues"], 1)
                self.assertEqual(result["tempo_engines_used"], {"rubberband-r3-speech": 1})
                self.assertEqual(Path(result["srt_path"]).read_bytes().replace(b"\r\n", b"\n"), source)
                audio, rate = sf.read(result["audio_path"], dtype="float32")
                self.assertEqual((rate, len(audio)), (48000, 60000))
                self.assertTrue(np.all(audio[:12000] == 0))
        self.assertEqual(self.backend.iter_synthesize.call_count, 3)
        self.backend.synthesize_variant.assert_not_called()


if __name__ == "__main__":
    unittest.main()
