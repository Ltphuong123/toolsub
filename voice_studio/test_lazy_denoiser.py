import json
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

from voxcpm.core import VoxCPM
from voxcpm.model.voxcpm2 import VoxCPM2Model


class LazyDenoiserTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        (self.root / "config.json").write_text(json.dumps({"architecture": "voxcpm2"}))
        self.reference = self.root / "reference.wav"
        self.reference.write_bytes(b"reference audio")

        self.tts = Mock(spec=VoxCPM2Model)
        self.tts.build_prompt_cache.return_value = {"mode": "reference"}

        def generate(**kwargs):
            yield torch.ones(1, 32), None, None

        self.tts._generate_with_prompt_cache.side_effect = generate
        model_patch = patch("voxcpm.core.VoxCPM2Model.from_local", return_value=self.tts)
        model_patch.start()
        self.addCleanup(model_patch.stop)
        self.enhancer = Mock()
        self.enhancer.enhance.side_effect = lambda source, output_path: shutil.copyfile(source, output_path)
        self.enhancer_factory = Mock(return_value=self.enhancer)
        module = types.ModuleType("voxcpm.zipenhancer")
        module.ZipEnhancer = self.enhancer_factory
        import_patch = patch.dict(sys.modules, {"voxcpm.zipenhancer": module})
        import_patch.start()
        self.addCleanup(import_patch.stop)

    def make_pipeline(self, **kwargs):
        return VoxCPM(str(self.root), optimize=False, lazy_denoiser=True, **kwargs)

    def speak(self, pipeline, **kwargs):
        return pipeline.generate(
            text="A new sentence.", reference_wav_path=str(self.reference), seed=42, **kwargs
        )

    def test_disabled_denoising_never_loads_model_or_dependencies(self):
        pipeline = self.make_pipeline()
        pipeline.denoiser.offload_after_use = True
        self.enhancer_factory.assert_not_called()
        # Block the import itself, so an eager import with deferred model
        # creation would also fail this test.
        with patch.dict(sys.modules, {"voxcpm.zipenhancer": None}):
            first = self.speak(pipeline, denoise=False)
            second = self.speak(pipeline, denoise=False)
        self.assertTrue(np.array_equal(first, second))
        self.enhancer_factory.assert_not_called()
        self.enhancer.enhance.assert_not_called()

    def test_first_denoising_request_loads_once_and_reuses_full_enhancement_path(self):
        pipeline = self.make_pipeline()
        pipeline.denoiser.offload_after_use = True
        settings = {"denoise": True, "prompt_wav_path": str(self.reference), "prompt_text": "Sample words."}
        first = self.speak(pipeline, **settings)
        self.enhancer_factory.assert_called_once_with("iic/speech_zipenhancer_ans_multiloss_16k_base")
        self.assertTrue(self.enhancer.offload_after_use)
        self.assertEqual(self.enhancer.enhance.call_count, 2)
        pipeline.denoiser.offload_after_use = False
        second = self.speak(pipeline, **settings)
        self.assertTrue(np.array_equal(first, second))
        self.assertFalse(self.enhancer.offload_after_use)
        self.assertEqual(self.enhancer.enhance.call_count, 4)
        self.assertEqual(self.enhancer_factory.call_count, 1)
        self.assertEqual(self.tts.build_prompt_cache.call_count, 2)

    def test_no_reference_does_not_initialize_denoiser(self):
        pipeline = self.make_pipeline()
        pipeline.generate(text="Design a voice.", denoise=True, seed=42)
        self.enhancer_factory.assert_not_called()

    def test_explicitly_disabled_or_missing_denoiser_remains_none(self):
        for settings in ({"enable_denoiser": False}, {"zipenhancer_model_path": None}):
            with self.subTest(settings=settings):
                pipeline = self.make_pipeline(**settings)
                self.assertIsNone(pipeline.denoiser)
                self.speak(pipeline, denoise=True)
        self.enhancer_factory.assert_not_called()

    def test_eager_loading_remains_default(self):
        pipeline = VoxCPM(str(self.root), optimize=False)
        self.assertIs(pipeline.denoiser, self.enhancer)
        self.enhancer_factory.assert_called_once()

    def test_failed_initialization_can_be_retried(self):
        self.enhancer_factory.side_effect = [RuntimeError("loading failed"), self.enhancer]
        pipeline = self.make_pipeline()
        with self.assertRaisesRegex(RuntimeError, "loading failed"):
            self.speak(pipeline, denoise=True)
        self.speak(pipeline, denoise=True)
        self.speak(pipeline, denoise=True)
        self.assertEqual(self.enhancer_factory.call_count, 2)
        self.assertEqual(self.enhancer.enhance.call_count, 2)

    def test_warmup_can_be_skipped_without_changing_default(self):
        for options, calls in (({"optimize": True}, 1), ({"optimize": True, "warmup": False}, 0),
                               ({"optimize": False}, 0)):
            with self.subTest(options=options):
                self.tts.generate.reset_mock()
                VoxCPM(str(self.root), enable_denoiser=False, **options)
                self.assertEqual(self.tts.generate.call_count, calls)
                if calls:
                    self.tts.generate.assert_called_once_with(
                        target_text="Hello, this is the first test sentence.", max_len=10
                    )

    def test_from_pretrained_forwards_lazy_and_warmup_options(self):
        pipeline = VoxCPM.from_pretrained(
            str(self.root), optimize=True, lazy_denoiser=True, warmup=False
        )
        self.tts.generate.assert_not_called()
        self.enhancer_factory.assert_not_called()
        self.speak(pipeline, denoise=True)
        self.enhancer_factory.assert_called_once()


if __name__ == "__main__":
    unittest.main()
