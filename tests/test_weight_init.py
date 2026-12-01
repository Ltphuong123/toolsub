"""Checkpoint loading must preserve weights, buffers and other loading threads."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
import unittest

import torch
from torch import nn

from voxcpm.utils.weight_init import CheckpointInitialization, assign_inference_weights


class SmallModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(5, 7)
        self.embed = nn.Embedding(13, 5, padding_idx=0)
        self.register_buffer("position", torch.arange(8), persistent=False)


class AudioModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(5, 7)
        self.audio_vae = nn.Sequential(nn.utils.weight_norm(nn.Conv1d(2, 3, 3)), nn.SiLU())
        # Match the lifecycle of nonpersistent RoPE caches and root parameters.
        self.register_buffer("rope", torch.linspace(-0.913, 0.923, 19), persistent=False)
        self.root_weight = nn.Parameter(torch.ones(3))


class TestCheckpointInitialization(unittest.TestCase):
    def test_full_checkpoint_preserves_exact_weights_and_runtime_buffers(self):
        original = SmallModel()
        checkpoint = {name: value.clone() for name, value in original.state_dict().items()}
        mode = CheckpointInitialization()
        with mode:
            loaded = SmallModel()
        assert mode.prepare_for_load(loaded, checkpoint)
        assert not mode._deferred
        loaded.load_state_dict(checkpoint, strict=True)
        for name, value in loaded.state_dict().items():
            assert torch.equal(value, checkpoint[name])
        assert torch.equal(loaded.position, original.position)
        assert torch.count_nonzero(loaded.embed.weight[0]) == 0


    def test_incomplete_checkpoint_initializes_missing_parameters_before_cast(self):
        torch.manual_seed(123)
        original = SmallModel()
        checkpoint = {name: value.clone() for name, value in original.state_dict().items()}
        checkpoint.pop("linear.weight")
        torch.manual_seed(123)
        mode = CheckpointInitialization()
        with mode:
            loaded = SmallModel()
        assert not mode.prepare_for_load(loaded, checkpoint)
        assert not mode._deferred
        # All skipped random writes replay in constructor order, in FP32.
        assert torch.equal(loaded.linear.weight, original.linear.weight)
        loaded.bfloat16()
        loaded.load_state_dict(checkpoint, strict=False)
        assert torch.equal(loaded.linear.weight, original.linear.weight.bfloat16())


    def test_mismatched_shape_replays_initialization_for_standard_load_error(self):
        mode = CheckpointInitialization()
        with mode:
            loaded = SmallModel()
        checkpoint = loaded.state_dict()
        checkpoint["linear.weight"] = torch.empty(1, 1)
        assert not mode.prepare_for_load(loaded, checkpoint)
        assert not mode._deferred
        assert torch.isfinite(loaded.linear.weight).all()
        assert torch.count_nonzero(loaded.linear.weight) > 0


    def test_deferred_initialization_is_local_to_loading_thread(self):
        entered = Event()
        finished = Event()

        def hold_loading_mode():
            with CheckpointInitialization():
                entered.set()
                assert finished.wait(5)

        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(hold_loading_mode)
            try:
                assert entered.wait(5)
                before = torch.random.get_rng_state().clone()
                ordinary = nn.Linear(5, 7)
                assert not torch.equal(before, torch.random.get_rng_state())
                assert torch.isfinite(ordinary.weight).all()
            finally:
                finished.set()
            future.result()

    def test_assign_preserves_lm_rope_cast_and_exact_float32_vae(self):
        ordinary = AudioModel()
        checkpoint = {
            name: value.clone().to(torch.float32 if name.startswith("audio_vae.") else torch.bfloat16)
            for name, value in ordinary.state_dict().items()
        }
        original_vae = {name: value.clone() for name, value in checkpoint.items() if name.startswith("audio_vae.")}
        # Confirm the test would detect an accidental VAE BF16 roundtrip.
        assert any(not torch.equal(value, value.bfloat16().float()) for value in original_vae.values())
        ordinary.bfloat16()
        ordinary.audio_vae.float()
        ordinary.load_state_dict(checkpoint)
        assigned = AudioModel()
        assign_inference_weights(assigned, checkpoint, torch.bfloat16)
        for name, value in ordinary.state_dict().items():
            other = assigned.state_dict()[name]
            assert value.dtype == other.dtype
            assert torch.equal(value, other)
        assert torch.equal(assigned.rope, ordinary.rope)
        assert assigned.rope.dtype == torch.bfloat16
        assert assigned.root_weight.dtype == torch.bfloat16
        for name, value in original_vae.items():
            assert assigned.state_dict()[name].dtype == torch.float32
            assert torch.equal(value, assigned.state_dict()[name])
        audio = torch.randn(1, 2, 8)
        with torch.inference_mode():
            assert torch.equal(assigned.audio_vae(audio), ordinary.audio_vae(audio))

    def test_assign_restores_vae_if_lm_cast_fails(self):
        class FailedCast(AudioModel):
            def to(self, *args, **kwargs):
                raise RuntimeError("cast failed")

        model = FailedCast()
        checkpoint = {name: value.clone() for name, value in model.state_dict().items()}
        vae = model.audio_vae
        with self.assertRaisesRegex(RuntimeError, "cast failed"):
            assign_inference_weights(model, checkpoint, torch.bfloat16)
        assert model.audio_vae is vae


if __name__ == "__main__":
    unittest.main()
