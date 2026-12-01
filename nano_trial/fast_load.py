"""Lower the cold-load cost of the pinned Nano VoxCPM2 runner.

The LM and its loader are unchanged. The VAE is constructed on meta and its
complete FP32 checkpoint is attached on CPU before one transfer to CUDA. Its
decoder still folds weight normalization on CUDA and then casts to FP16,
exactly as the upstream runner does. Install at the worker's module level so
Windows multiprocessing children also install the adapter.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import time
from zipfile import is_zipfile


def _load_vae_on_cpu(vae_type, config, checkpoint_path):
    import torch

    checkpoint_path = Path(checkpoint_path)
    # The supplied checkpoint records CUDA tensors. Mapping to CPU avoids a
    # duplicate 359 MiB allocation on the GPU while copying its weights.
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True,
        mmap=is_zipfile(checkpoint_path),
    )
    with torch.device("meta"):
        vae = vae_type(config=config)
    vae.load_state_dict(checkpoint["state_dict"], strict=True, assign=True)
    if any(value.is_meta for value in (*vae.parameters(), *vae.buffers())):
        raise ValueError("The Nano VAE checkpoint did not materialize every parameter and buffer.")
    return vae


def install_fast_load(*, enabled: bool | None = None) -> bool:
    """Install once per process; LoRA continues to use the upstream loader."""
    if enabled is None:
        enabled = os.environ.get("NANO_FAST_LOAD", "0") == "1"
    if not enabled:
        return False

    import torch
    from nanovllm_voxcpm.models.voxcpm2 import runner

    original = runner.VoxCPM2Runner.init_model
    if getattr(original, "_nano_fast_load", False):
        return True

    def init_model(self, model_config, model_path):
        if self.lora_config is not None:
            return original(self, model_config, model_path)

        started = time.perf_counter()
        self.model = runner.VoxCPM2Model(
            model_config, self.inference_timesteps, lora_config=self.lora_config,
        )
        runner.load_model(self.model, model_path)
        lm_loaded = time.perf_counter()

        default_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float32)
            self.vae = _load_vae_on_cpu(
                runner.AudioVAEV2, model_config.audio_vae_config,
                Path(model_path) / "audiovae.pth",
            )
            vae_loaded = time.perf_counter()
            # Keep the original FP32 values through transfer and GPU folding;
            # moving/folding in BF16 or folding on CPU changes decoder values.
            self.vae.to(device=next(self.model.parameters()).device)
            self._prepare_vae_decoder_for_inference()
            vae_prepared = time.perf_counter()
            self.vae_streaming_decoder = self.vae.streaming_decoder(self._config.max_num_seqs)
            self.vae_streaming_decoder.warmup(self.feat_dim, self.patch_size)
        finally:
            torch.set_default_dtype(default_dtype)

        # Host wall times intentionally add no CUDA synchronization to startup.
        print("NANO_LOAD " + json.dumps({
            "lm_host_seconds": lm_loaded - started,
            "vae_cpu_seconds": vae_loaded - lm_loaded,
            "vae_transfer_fold_host_seconds": vae_prepared - vae_loaded,
            "vae_warmup_host_seconds": time.perf_counter() - vae_prepared,
            "init_host_seconds": time.perf_counter() - started,
        }), flush=True)

    init_model._nano_fast_load = True
    runner.VoxCPM2Runner.init_model = init_model
    return True
