"""Avoid random initialization when a complete checkpoint replaces it.

TorchFunctionMode is scoped to the loading thread. In particular, this does
not monkeypatch torch.nn.init for other models being constructed concurrently.
"""

from collections.abc import Mapping

import torch
from torch import nn
from torch.overrides import TorchFunctionMode


class CheckpointInitialization(TorchFunctionMode):
    """Defer random initializers, replaying them for incomplete checkpoints.

Constants, zeros, RoPE buffers and explicit torch.randn calls retain their
normal construction. Use only around construction of a checkpoint-backed
inference model, not around VAE weight normalization or LoRA construction.
"""

    _RANDOM_INITIALIZERS = frozenset(
        (nn.init.kaiming_uniform_, nn.init.uniform_, nn.init.normal_)
    )

    def __init__(self):
        super().__init__()
        self._deferred = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func in self._RANDOM_INITIALIZERS:
            self._deferred.append((func, args, kwargs))
            return args[0] if args else kwargs["tensor"]
        return func(*args, **kwargs)

    def prepare_for_load(self, model: nn.Module, state_dict: Mapping) -> bool:
        """Discard deferred writes only if every model state has matching data.

        A partial or differently shaped checkpoint follows the normal loader
        behavior: initialize parameters first, then let load_state_dict report
        incompatibilities. Drop tensor references before dtype conversion.
        """
        try:
            complete = all(
                name in state_dict and state_dict[name].shape == tensor.shape
                for name, tensor in model.state_dict().items()
            )
            if not complete:
                for func, args, kwargs in self._deferred:
                    func(*args, **kwargs)
            return complete
        finally:
            self._deferred.clear()


def assign_inference_weights(model: nn.Module, state_dict: Mapping, lm_dtype) -> None:
    """Attach a complete checkpoint before moving a new model to the GPU.

    This avoids reading/casting uninitialized FP32 parameters and a second CPU
    copy of the checkpoint. Keep the VAE's loaded FP32 bits through the LM cast;
    its weight-normalization hooks rebuild computed weights on first use.
    Call only for a complete, matching checkpoint and a fresh inference model.
    """
    model.load_state_dict(state_dict, strict=False, assign=True)
    audio_vae = model.audio_vae
    try:
        model.audio_vae = None
        model.to(lm_dtype)
    finally:
        model.audio_vae = audio_vae
