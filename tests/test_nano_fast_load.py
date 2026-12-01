"""The isolated Nano loader must preserve exact VAE weights and reject gaps."""
from pathlib import Path
import tempfile
import unittest
import warnings

import torch
from torch import nn
from torch.nn.utils import remove_weight_norm, weight_norm

from nano_trial.fast_load import _load_vae_on_cpu


class SmallVAE(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            self.encoder = weight_norm(nn.Conv1d(2, 3, 3))
            self.decoder = weight_norm(nn.Conv1d(3, 2, 3))
        self.register_buffer("sample_rates", torch.tensor([20000, 30000], dtype=torch.int32))


class TestNanoFastLoad(unittest.TestCase):
    def test_meta_assign_keeps_exact_fp32_weights_buffers_and_forward(self):
        original = SmallVAE()
        checkpoint = {name: value.clone() for name, value in original.state_dict().items()}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "vae.pth"
            torch.save({"state_dict": checkpoint}, path)
            loaded = _load_vae_on_cpu(SmallVAE, None, path)
        for name, value in loaded.state_dict().items():
            self.assertFalse(value.is_meta)
            self.assertEqual(value.device.type, "cpu")
            self.assertEqual(value.dtype, checkpoint[name].dtype)
            self.assertTrue(torch.equal(value, checkpoint[name]))
        remove_weight_norm(original.decoder)
        remove_weight_norm(loaded.decoder)
        self.assertTrue(torch.equal(original.decoder.weight, loaded.decoder.weight))
        audio = torch.linspace(-1, 1, 32).reshape(1, 2, 16)
        with torch.inference_mode():
            self.assertTrue(torch.equal(
                original.decoder(original.encoder(audio)),
                loaded.decoder(loaded.encoder(audio)),
            ))

    def test_missing_parameter_fails_before_inference(self):
        checkpoint = SmallVAE().state_dict()
        checkpoint.pop("encoder.weight_v")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "vae.pth"
            torch.save({"state_dict": checkpoint}, path)
            with self.assertRaisesRegex(RuntimeError, "encoder.weight_v"):
                _load_vae_on_cpu(SmallVAE, None, path)

    def test_legacy_checkpoint_without_mmap_keeps_weights(self):
        checkpoint = SmallVAE().state_dict()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "legacy.pth"
            torch.save({"state_dict": checkpoint}, path, _use_new_zipfile_serialization=False)
            loaded = _load_vae_on_cpu(SmallVAE, None, path)
        for name, value in loaded.state_dict().items():
            self.assertTrue(torch.equal(value, checkpoint[name]))


if __name__ == "__main__":
    unittest.main()
