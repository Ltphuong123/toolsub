"""Generate the same SRT cues at concurrency one and two on an isolated engine."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRITON_CACHE_DIR", str(ROOT / ".runtime/nano-triton"))
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(ROOT / ".runtime/nano-inductor"))


def update(**values):
    print(json.dumps(values, ensure_ascii=False), flush=True)


async def trial(args):
    import numpy as np
    import soundfile as sf
    import torch
    from nanovllm_voxcpm import VoxCPM
    from voice_studio.srt_audio import parse_srt

    data = ROOT / "data/voice_studio"
    settings_file = data / "srt/settings.json"
    settings = json.loads(settings_file.read_text("utf-8")) if settings_file.is_file() else {}
    voice_id = args.voice_id or settings.get("voice_id")
    if not isinstance(voice_id, str) or not re.fullmatch(r"[a-f0-9]{32}", voice_id):
        raise ValueError("Specify --voice-id from the saved voice library")
    directory = data / "voices" / voice_id
    if directory.resolve() != directory.absolute():
        raise ValueError("Voice sample must be inside the original library")
    voice = json.loads((directory / "voice.json").read_text("utf-8"))
    reference = (directory / "reference.wav").read_bytes()
    document = parse_srt(Path(args.srt).read_bytes())
    cues = document.cues[:args.cues]
    output = ROOT / "output/nano-trial" / uuid.uuid4().hex[:12]
    output.mkdir(parents=True)
    seed = int(settings.get("seed", voice.get("seed", 42)))
    # This upstream revision always disables Dynamo/CUDA Graphs on Windows.
    effective_eager = args.eager or sys.platform == "win32"
    update(stage="loading", output=str(output), voice=voice["name"], cues=len(cues), eager=effective_eager)
    started = time.perf_counter()
    server = VoxCPM.from_pretrained(
        model=str(ROOT / "pretrained_models/VoxCPM2"), devices=[0], inference_timesteps=10,
        max_num_batched_tokens=args.max_model_len, max_num_seqs=2, max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization, enforce_eager=effective_eager,
    )
    report = {"voice_id": voice_id, "seed": seed, "steps": 10, "cfg": 2.0, "eager": effective_eager,
              "srt_sha256": hashlib.sha256(Path(args.srt).read_bytes()).hexdigest(),
              "reference_sha256": hashlib.sha256(reference).hexdigest(), "cue_count": len(cues),
              "gpu_memory_utilization": args.gpu_memory_utilization, "max_model_len": args.max_model_len,
              "max_generate_length": args.max_generate_length, "phases": []}
    try:
        await asyncio.wait_for(server.wait_for_ready(), timeout=240)
        info = await server.get_model_info()
        report["model_info"] = info
        report["load_seconds"] = time.perf_counter()-started
        rate = info["sample_rate"]
        update(stage="ready", load_seconds=report["load_seconds"], model=report["model_info"])
        latents = await server.encode_latents(reference, "wav")

        async def generate(cue, folder, number):
            begin = time.perf_counter()
            first, chunks = None, []
            async for chunk in server.generate(
                target_text=cue.text, prompt_latents=latents, prompt_text=voice["transcript"],
                ref_audio_latents=latents, cfg_value=2.0, seed=seed,
                max_generate_length=args.max_generate_length,
            ):
                if first is None:
                    first = time.perf_counter()-begin
                chunks.append(np.asarray(chunk, dtype=np.float32).reshape(-1))
            if not chunks:
                raise RuntimeError("Nano-vLLM returned no waveform")
            if len(chunks) >= args.max_generate_length:
                raise RuntimeError("Generation hit the trial length limit; increase --max-generate-length and --max-model-len")
            audio = np.concatenate(chunks)
            if not len(audio) or not np.isfinite(audio).all() or np.max(np.abs(audio)) <= 1e-5:
                raise RuntimeError("Nano-vLLM returned an invalid/silent waveform")
            # Match Gradio's existing per-cue PCM conversion for listening.
            pcm = (audio / np.max(np.abs(audio)) * 32767).astype(np.int16)
            path = folder / f"cue-{number:02}.wav"
            sf.write(path, pcm, rate, subtype="PCM_16")
            return {"cue": number, "seconds": time.perf_counter()-begin, "ttfb": first,
                    "duration": len(audio)/rate, "frames": len(audio), "path": str(path),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

        warm = output / "warmup"
        warm.mkdir()
        update(stage="warmup")
        await asyncio.wait_for(generate(cues[0], warm, 1), timeout=180)
        await asyncio.wait_for(asyncio.gather(
            generate(cues[0], warm, 2), generate(cues[min(1, len(cues)-1)], warm, 3),
        ), timeout=180)
        for concurrency in (1, 2):
            folder = output / f"batch-{concurrency}"
            folder.mkdir()
            semaphore = asyncio.Semaphore(concurrency)

            async def limited(number, cue):
                async with semaphore:
                    result = await generate(cue, folder, number)
                    update(stage="generated", batch=concurrency, **result)
                    return result

            begin = time.perf_counter()
            results = await asyncio.wait_for(asyncio.gather(*[
                limited(i+1, cue) for i, cue in enumerate(cues)
            ]), timeout=300)
            phase = {"concurrency": concurrency, "total_seconds": time.perf_counter()-begin, "rows": results}
            report["phases"].append(phase)
            (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            update(stage="phase_complete", batch=concurrency, seconds=phase["total_seconds"])
        report["batch_speedup"] = report["phases"][0]["total_seconds"] / report["phases"][1]["total_seconds"]
        (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        (ROOT / ".runtime/nano-result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        update(stage="complete", batch_speedup=report["batch_speedup"], report=str(output / "report.json"))
    except Exception as error:
        report.update(status="failed", error=str(error))
        (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        raise
    finally:
        await asyncio.wait_for(server.stop(), timeout=30)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--srt", default=str(ROOT / "nano_trial/sample.srt"))
    parser.add_argument("--voice-id")
    parser.add_argument("--cues", type=int, default=10, choices=range(1, 51))
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--gpu-memory-utilization", type=float, default=.9)
    parser.add_argument("--max-model-len", type=int, default=1024)
    parser.add_argument("--max-generate-length", type=int, default=512)
    asyncio.run(trial(parser.parse_args()))


if __name__ == "__main__":
    main()
