"""High-quality offline speech stretching with the official Rubber Band R3 CLI.

R3 offline mode analyses the source, then performs one time-stretch operation.
The analysis pass is not another stretch. Floating-point WAVs keep the source
precision; private temporary files are always removed when the operation ends.

Primary references:
https://breakfastquay.com/rubberband/integration.html
https://github.com/breakfastquay/rubberband/blob/default/main/main.cpp
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf


MAX_OUTPUT_BYTES = 256 * 1024 * 1024
_ROOT = Path(__file__).resolve().parent.parent


class RubberBandUnavailable(RuntimeError):
    """The R3 command-line tool is not installed at any configured location."""


class SpeechSpeedError(ValueError):
    """R3 could not safely produce the requested speech waveform."""


@lru_cache(maxsize=1)
def _bundled_rubberband(tools: Path) -> Path | None:
    # Prefer the application's known R3 installation over an older system CLI
    # which may also be named "rubberband" but not understand --fine.
    for pattern in ("rubberband-r3.exe", "rubberband.exe", "rubberband-r3", "rubberband"):
        candidates = sorted(tools.rglob(pattern), reverse=True)
        for candidate in candidates:
            if candidate.is_file():
                return candidate.resolve()
    return None


def find_rubberband(executable: Path | str | None = None) -> str:
    configured = executable or os.environ.get("VOICE_STUDIO_RUBBERBAND")
    if configured:
        candidate = Path(str(configured)).expanduser()
        found = candidate if candidate.is_file() else shutil.which(str(configured))
        if found:
            return str(Path(found).resolve())
        raise RubberBandUnavailable(f"Không tìm thấy Rubber Band R3 tại đường dẫn đã cấu hình: {configured}")
    tools = _ROOT / "tools"
    bundled = _bundled_rubberband(tools)
    if bundled is not None and not bundled.is_file():
        _bundled_rubberband.cache_clear()
        bundled = _bundled_rubberband(tools)
    if bundled is not None:
        return str(bundled)
    # Allow the existing installer to make a missing bundled CLI available
    # without a restart. An explicit executable always takes precedence.
    _bundled_rubberband.cache_clear()
    for name in ("rubberband-r3", "rubberband"):
        found = shutil.which(name)
        if found:
            return str(Path(found).resolve())
    raise RubberBandUnavailable("Chưa cài Rubber Band R3 để chỉnh tốc độ với chất lượng cao.")


def _validate_audio(audio: np.ndarray) -> np.ndarray:
    try:
        samples = np.asarray(audio, dtype=np.float32)
    except (TypeError, ValueError, OverflowError) as error:
        raise SpeechSpeedError("Dữ liệu audio để chỉnh tốc độ không hợp lệ.") from error
    if samples.ndim != 1 or not samples.size or not np.isfinite(samples).all():
        raise SpeechSpeedError("Audio để chỉnh tốc độ phải là mono, không rỗng và không có NaN/Inf.")
    return np.ascontiguousarray(samples)


def stretch_speech(
    audio: np.ndarray,
    sample_rate: int,
    tempo: float,
    *,
    executable: Path | str | None = None,
    temp_root: Path | str | None = None,
    max_output_bytes: int = MAX_OUTPUT_BYTES,
) -> np.ndarray:
    """Stretch mono float audio once, keeping pitch and the original gain.

    ``tempo`` is a speed multiplier: 1.25 means a duration divided by 1.25.
    It may exceed 2 for a short SRT window. The caller controls that policy.
    Only one rounding sample may be padded or dropped at the very end; larger
    duration mismatches fail rather than silently removing speech.

    The CLI normally restarts its stretch at a lower gain if it encounters
    clipping. We instead attenuate by an exact power of two to provide at least
    18 dB headroom, disable retries, and restore that gain after reading floats.
    An unexpected clipped result fails. Final export owns any peak protection.
    """
    if not isinstance(sample_rate, (int, np.integer)) or not 8000 <= sample_rate <= 192000:
        raise SpeechSpeedError("Tần số lấy mẫu phải từ 8.000 đến 192.000 Hz.")
    if isinstance(tempo, bool) or not isinstance(tempo, (int, float, np.number)) or not math.isfinite(tempo) or tempo <= 0:
        raise SpeechSpeedError("Tốc độ phải là một số hữu hạn lớn hơn 0.")
    if not isinstance(max_output_bytes, int) or max_output_bytes < 4:
        raise SpeechSpeedError("Giới hạn bộ nhớ audio không hợp lệ.")
    samples = _validate_audio(audio)
    target = len(samples) / float(tempo)
    if not math.isfinite(target) or target * 4 > max_output_bytes or samples.nbytes > max_output_bytes:
        raise SpeechSpeedError("Mục audio quá dài cho giới hạn bộ nhớ khi chỉnh tốc độ. Hãy chia nhỏ lời thoại.")
    expected_frames = int(math.floor(target + .5))
    if expected_frames < 1:
        raise SpeechSpeedError("Khung audio quá ngắn để giữ lại lời thoại.")
    if float(tempo) == 1.0:
        return samples.copy()
    command_path = find_rubberband(executable)
    peak = float(np.max(np.abs(samples)))
    attenuation = max(0, math.ceil(math.log2(peak / .125))) if peak > .125 else 0
    prepared = np.ldexp(samples, -attenuation)
    timeout = max(30.0, min(600.0, len(samples) / sample_rate * 6 + 10))
    try:
        with tempfile.TemporaryDirectory(prefix="giong-nha-r3-", dir=temp_root) as directory:
            source = Path(directory) / "source.wav"
            output = Path(directory) / "stretched.wav"
            sf.write(source, prepared, sample_rate, format="WAV", subtype="FLOAT")
            # The official Windows CLI uses narrow argv paths. Relative ASCII
            # filenames plus a Unicode-capable process cwd also work when the
            # Windows account name or temp directory contains Vietnamese.
            command = [
                command_path, "--fine", "--no-threads", "--centre-focus", "--ignore-clipping",
                "--quiet", "--tempo", format(float(tempo), ".17g"), source.name, output.name,
            ]
            try:
                process = subprocess.run(
                    command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE, timeout=timeout, cwd=directory,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except subprocess.TimeoutExpired as error:
                raise SpeechSpeedError("Rubber Band R3 xử lý quá lâu; hãy chia nhỏ mục phụ đề.") from error
            except OSError as error:
                raise SpeechSpeedError(f"Không khởi chạy được Rubber Band R3: {error}") from error
            if process.returncode:
                detail = (process.stderr or b"").decode("utf-8", errors="replace").strip()[-1200:]
                raise SpeechSpeedError(f"Rubber Band R3 không chỉnh được tốc độ: {detail or process.returncode}")
            if not output.is_file():
                raise SpeechSpeedError("Rubber Band R3 không tạo file audio kết quả.")
            info = sf.info(output)
            if (info.samplerate != sample_rate or info.channels != 1 or info.subtype != "FLOAT"
                    or info.frames * 4 > max_output_bytes or abs(info.frames - expected_frames) > 1):
                raise SpeechSpeedError("Audio Rubber Band R3 sai định dạng hoặc thời lượng; không cắt lời thoại để lấp khung.")
            result, _ = sf.read(output, dtype="float32")
            result = _validate_audio(result)
            if float(np.max(np.abs(result))) >= .999999:
                raise SpeechSpeedError("Rubber Band R3 tạo đỉnh âm thanh bị cắt; từ chối dùng audio bị méo.")
    except SpeechSpeedError:
        raise
    except (OSError, RuntimeError) as error:
        raise SpeechSpeedError(f"Không xử lý được file audio tạm của Rubber Band R3: {error}") from error
    if len(result) > expected_frames:
        result = result[:expected_frames].copy()
    elif len(result) < expected_frames:
        result = np.pad(result, (0, expected_frames - len(result)))
    result = np.ldexp(result, attenuation)
    if not np.isfinite(result).all():
        raise SpeechSpeedError("Audio Rubber Band R3 có mức tín hiệu không hợp lệ sau khi khôi phục âm lượng.")
    return np.ascontiguousarray(result, dtype=np.float32)
