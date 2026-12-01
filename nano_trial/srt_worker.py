"""Isolated Nano runtime; JSON-line commands come only from the local UI process."""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import sys
import traceback

# Install in this module as well as multiprocessing's spawned copy. Keep the
# pinned vendor checkout unchanged and permit isolated eager A/B trials.
os.environ.setdefault("NANO_FAST_LOAD", "1")
from fast_load import install_fast_load
from runtime import install_runtime
from pipeline import ordered_slots
from voice_context import VoiceContext, concurrency_value

install_fast_load()
install_runtime()


def emit(**value):
    print("NANO_EVENT " + json.dumps(value, ensure_ascii=False), flush=True)


async def main():
    import numpy as np
    import soundfile as sf
    from nanovllm_voxcpm import VoxCPM

    config = json.loads(await asyncio.to_thread(sys.stdin.readline))
    concurrency = concurrency_value(config.get("concurrency", 2))
    capacity = concurrency_value(config.get("engine_capacity", concurrency))
    if concurrency > capacity:
        raise ValueError("Số câu song song vượt dung lượng Nano đã nạp.")
    folder = Path(config["work_directory"])
    server = VoxCPM.from_pretrained(
        model=config["model"], devices=[0], inference_timesteps=config["steps"],
        max_num_batched_tokens=1024, max_num_seqs=capacity, max_model_len=1024,
        gpu_memory_utilization=.9, enforce_eager=True,
    )
    try:
        await asyncio.wait_for(server.wait_for_ready(), timeout=240)
        info = await server.get_model_info()
        rate = info["sample_rate"]
        voice = VoiceContext(server.encode_latents, capacity)
        await voice.configure(config)
        emit(type="ready", sample_rate=rate)

        async def generate(parts, path):
            complete = []
            for part in parts:
                chunks = []
                async for chunk in server.generate(
                    target_text=part, ref_audio_latents=voice.latents,
                    prompt_latents=voice.latents if voice.config["use_prompt_text"] else None,
                    prompt_text=voice.config["transcript"] if voice.config["use_prompt_text"] else "",
                    cfg_value=voice.config["cfg"], seed=voice.config["seed"], max_generate_length=512,
                ):
                    chunks.append(np.asarray(chunk, dtype=np.float32).reshape(-1))
                if not chunks or len(chunks) >= 512:
                    raise ValueError("Nano không hoàn tất câu trong giới hạn sinh; không xuất câu bị cắt.")
                audio = np.concatenate(chunks)
                peak = np.max(np.abs(audio))
                if not np.isfinite(audio).all() or peak <= 1e-5:
                    raise ValueError("Nano trả về âm thanh rỗng hoặc không hợp lệ.")
                # Same per-part PCM scaling as the normal Gradio output.
                pcm = (audio / peak * 32767).astype(np.int16)
                if complete:
                    complete.append(np.zeros(round(rate * .18), dtype=np.int16))
                complete.append(pcm)
            # File encoding/writes must not stall the other active GPU requests
            # sharing this event loop. Keep the exact same PCM samples/format.
            await asyncio.to_thread(sf.write, path, np.concatenate(complete), rate, subtype="PCM_16")
            return str(path)

        while line := await asyncio.to_thread(sys.stdin.readline):
            command = json.loads(line)
            if command.get("op") == "configure":
                await voice.configure(command)
                emit(type="configured")
                continue
            voice.require_voice()
            concurrency = voice.config["concurrency"]
            items = command["items"]
            streaming = command.get("op") == "stream"
            if not items or not streaming and len(items) > concurrency:
                raise ValueError(f"Nano chỉ nhận tối đa {concurrency} câu cùng lúc.")
            paths = [folder / f"{command['id']}-{index}.wav" for index in range(len(items))]
            try:
                if streaming:
                    async def generate_item(item):
                        parts, path = item
                        return await asyncio.wait_for(generate(parts, path), timeout=300)

                    stream = ordered_slots(zip(items, paths), generate_item, max_concurrent=concurrency)
                    try:
                        async for index, path in stream:
                            emit(type="cue", id=command["id"], index=index, path=path, sample_rate=rate)
                            # Backpressure bounds files waiting for the CPU. The
                            # next GPU calls are already active before yield.
                            acknowledgment = json.loads(await asyncio.to_thread(sys.stdin.readline))
                            if acknowledgment != {"op": "ack", "id": command["id"], "index": index}:
                                raise ValueError("Phản hồi Nano không khớp câu đang xử lý.")
                    finally:
                        await stream.aclose()
                    emit(type="done", id=command["id"], count=len(items))
                else:
                    results = await asyncio.wait_for(asyncio.gather(*[
                        generate(parts, path) for parts, path in zip(items, paths)
                    ]), timeout=300)
                    emit(type="audio", paths=results, sample_rate=rate)
            except Exception as error:
                emit(type="error", message=str(error))
                # A failed batch may leave another request active: stop this
                # engine rather than mix unfinished audio into the next file.
                raise
    finally:
        await asyncio.wait_for(server.stop(), timeout=30)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as error:
        emit(type="error", message=str(error))
        traceback.print_exc()
        sys.exit(1)
