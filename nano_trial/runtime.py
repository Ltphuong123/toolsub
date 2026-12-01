"""Small, deterministic CUDA graphs for Nano's Windows diffusion hot path.

The upstream Windows runner remains eager. Only the stateless CFM forward is
captured; seed generation, LM/KV state and the streaming VAE stay outside it.
"""
from __future__ import annotations

import functools
import json
import os
import sys
import time


_INPUTS = ("mu", "cond", "temperature", "cfg_value", "z_noise")


def _log(**values):
    print("NANO_RUNTIME " + json.dumps(values, ensure_ascii=False), file=sys.stderr, flush=True)


class _CFMGraphs:
    """Replay configured batch shapes up to four; unsupported inputs stay eager."""

    def __init__(self, original, torch_module, max_batch_size=2):
        self._original = original
        self._torch = torch_module
        self._max_batch_size = max(1, min(4, max_batch_size))
        self._graphs = {}
        self._pool = None
        self._enabled = True

    def _signature(self, values):
        if not self._enabled or any(value is None for value in values.values()):
            return None
        mu = values["mu"]
        if mu.ndim != 2 or not 1 <= mu.shape[0] <= self._max_batch_size:
            return None
        # Explicit noise is essential: replay must not change request RNG state.
        if any(not value.is_cuda or value.device != mu.device for value in values.values()):
            return None
        return tuple((name, tuple(value.shape), value.dtype, value.device) for name, value in values.items())

    def _capture(self, values, signature):
        torch = self._torch
        started = time.perf_counter()
        buffers = {name: value.clone() for name, value in values.items()}
        stream = torch.cuda.Stream(device=values["mu"].device)
        stream.wait_stream(torch.cuda.current_stream())
        # Run the same operations before capture so Triton/FlashAttention kernels
        # and cuBLAS workspaces are initialized outside the captured region.
        with torch.cuda.stream(stream):
            for _ in range(2):
                reference = self._original(**buffers)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize(values["mu"].device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._pool, stream=stream):
            output = self._original(**buffers)
        graph.replay()
        if not torch.equal(output, reference):
            raise RuntimeError("CFM CUDA Graph output differs from eager; keeping eager inference")
        if self._pool is None:
            self._pool = graph.pool()
        entry = (signature, buffers, graph, output)
        self._graphs[values["mu"].shape[0]] = entry
        _log(type="cfm_graph", batch=values["mu"].shape[0], verified=True,
             seconds=round(time.perf_counter() - started, 3))
        return entry

    def __call__(self, mu, cond, temperature, cfg_value, z_noise=None):
        values = dict(zip(_INPUTS, (mu, cond, temperature, cfg_value, z_noise)))
        signature = self._signature(values)
        if signature is None:
            return self._original(**values)
        batch = mu.shape[0]
        entry = self._graphs.get(batch)
        # Never grow the graph cache for alternative feature/decoder shapes.
        if entry is not None and entry[0] != signature:
            return self._original(**values)
        try:
            if entry is None:
                entry = self._capture(values, signature)
            _, buffers, graph, output = entry
            for name, value in values.items():
                buffers[name].copy_(value)
            graph.replay()
            return output
        except Exception as error:
            # Keep the upstream implementation available if a driver/kernel
            # cannot capture this graph. Do not bypass KV memory auto sizing.
            self._enabled = False
            self._graphs.clear()
            self._pool = None
            _log(type="cfm_graph_fallback", message=str(error))
            entry = buffers = graph = output = None
        # Leave the exception handler before eager fallback so its traceback
        # no longer retains a failed capture's buffers or graph memory pool.
        return self._original(**values)


def _patch_runner(runner_class, torch_module):
    original = runner_class.init_model
    if getattr(original, "_nano_cfm_graph", False):
        return

    @functools.wraps(original)
    def init_model(self, model_config, model_path):
        original(self, model_config, model_path)
        # This adapter is for the unmodified saved-voice model. LoRA changes
        # introduce additional mutable execution contexts and stay eager.
        if self.lora_config is not None:
            return
        cfm = self.model.feat_decoder
        max_batch_size = getattr(getattr(self, "_config", None), "max_num_seqs", 2)
        graphs = _CFMGraphs(cfm.forward, torch_module, max_batch_size)
        cfm.forward = graphs
        # Capture every supported shape before warmup/allocate_kv_cache. Graph
        # pools then count in the allocator's measured memory budget, including
        # shapes which ordinary prefill warmup does not exercise.
        with torch_module.inference_mode():
            # Largest first lets the smaller capture reuse the existing pool.
            for batch in range(graphs._max_batch_size, 0, -1):
                values = self.model.make_dummy_diffusion_inputs(batch)
                # Nonzero deterministic inputs exercise CFG and denoising
                # during exact eager/graph validation without consuming RNG.
                for value in values.values():
                    value.fill_(1)
                values["cfg_value"].fill_(2)
                graphs(**values)

    init_model._nano_cfm_graph = True
    runner_class.init_model = init_model


def install_runtime():
    """Install in each spawned process; set NANO_CFM_GRAPH=0 for an eager A/B."""
    if os.environ.get("NANO_CFM_GRAPH", "1").strip().lower() in {"0", "false", "off"}:
        return False
    import torch
    from nanovllm_voxcpm.models.voxcpm2.runner import VoxCPM2Runner

    _patch_runner(VoxCPM2Runner, torch)
    return True
