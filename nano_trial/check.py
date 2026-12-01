"""Check the isolated runtime and execute the kernels Nano-vLLM actually uses."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TRITON_CACHE_DIR", str(ROOT / ".runtime/nano-triton"))
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(ROOT / ".runtime/nano-inductor"))

import triton
import triton.language as tl


@triton.jit
def add_kernel(x, y, output, count: tl.constexpr, BLOCK: tl.constexpr):
    indexes = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = indexes < count
    tl.store(output + indexes, tl.load(x + indexes, valid) + tl.load(y + indexes, valid), valid)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--imports-only", action="store_true")
    args = parser.parse_args()
    import torch
    from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
    from nanovllm_voxcpm import VoxCPM
    from nanovllm_voxcpm.models.voxcpm2.server import AsyncVoxCPM2ServerPool

    report = {"versions": {name: importlib.metadata.version(name) for name in (
        "torch", "torchaudio", "triton-windows", "flash-attn", "nano-vllm-voxcpm", "transformers", "torchcodec",
    )}, "imports_ok": True}
    print(json.dumps(report), flush=True)
    if args.imports_only:
        (ROOT / ".runtime/nano-imports.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the isolated Nano environment")

    torch.manual_seed(42)
    with torch.inference_mode():
        x, y = torch.randn(1024, device="cuda"), torch.randn(1024, device="cuda")
        output = torch.empty_like(x)
        add_kernel[(4,)](x, y, output, 1024, BLOCK=256)
        torch.testing.assert_close(output, x + y, rtol=0, atol=0)
        report["triton_kernel_ok"] = True
        q = torch.randn(16, 4, 64, device="cuda", dtype=torch.bfloat16)
        k, v = torch.randn(16, 2, 64, device="cuda", dtype=torch.bfloat16), torch.randn(16, 2, 64, device="cuda", dtype=torch.bfloat16)
        lengths = torch.tensor([0, 8, 16], device="cuda", dtype=torch.int32)
        actual = flash_attn_varlen_func(q, k, v, lengths, lengths, 8, 8, causal=True)
        expected = torch.cat([torch.nn.functional.scaled_dot_product_attention(
            q[i:i+8].transpose(0, 1)[None].float(),
            k[i:i+8].transpose(0, 1)[None].float().repeat_interleave(2, dim=1),
            v[i:i+8].transpose(0, 1)[None].float().repeat_interleave(2, dim=1), is_causal=True,
        )[0].transpose(0, 1) for i in (0, 8)])
        torch.testing.assert_close(actual.float(), expected, atol=.025, rtol=.025)
        report["flash_varlen_ok"] = True
        query = torch.randn(2, 1, 4, 64, device="cuda", dtype=torch.bfloat16)
        keys = torch.randn(2, 256, 2, 64, device="cuda", dtype=torch.bfloat16)
        values = torch.randn_like(keys)
        table = torch.tensor([[0], [1]], device="cuda", dtype=torch.int32)
        sizes = torch.tensor([8, 11], device="cuda", dtype=torch.int32)
        actual = flash_attn_with_kvcache(query, keys, values, cache_seqlens=sizes, block_table=table, causal=True)
        expected = torch.cat([torch.nn.functional.scaled_dot_product_attention(
            query[i:i+1].transpose(1, 2).float(),
            keys[i:i+1, :size].transpose(1, 2).float().repeat_interleave(2, dim=1),
            values[i:i+1, :size].transpose(1, 2).float().repeat_interleave(2, dim=1),
        ).transpose(1, 2) for i, size in enumerate((8, 11))])
        torch.testing.assert_close(actual.float(), expected, atol=.025, rtol=.025)
        report.update(flash_paged_kv_ok=True, gpu=torch.cuda.get_device_name(0), capability=torch.cuda.get_device_capability(0))
    (ROOT / ".runtime/nano-kernels.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
