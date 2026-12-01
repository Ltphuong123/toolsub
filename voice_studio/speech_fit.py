"""FFmpeg WSOLA stretching for speech that needs moderate speed changes."""
from __future__ import annotations

import math
import subprocess

import numpy as np

MAX_BYTES = 256 * 1024 * 1024


class SpeechFitError(ValueError):
    pass


def stretch_wsola(audio: np.ndarray, rate: int, tempo: float, ffmpeg: str) -> np.ndarray:
    """Use one WSOLA pass, rejecting output whose speech exceeds exact duration.

    A zero tail flushes the filter. Only a verified near-zero suffix is removed;
    the caller can select offline R3 if WSOLA cannot fit without cutting signal.
    """
    samples = np.asarray(audio, dtype=np.float32)
    if (samples.ndim != 1 or not len(samples) or not np.isfinite(samples).all()
            or not isinstance(rate, (int, np.integer)) or not 8000 <= rate <= 192000
            or not math.isfinite(tempo) or not .5 <= tempo <= 2):
        raise SpeechFitError("WSOLA dùng audio mono hợp lệ và tốc độ từ 0,5× đến 2×.")
    expected = math.floor(len(samples) / tempo + .5)
    if expected < 1 or max(samples.nbytes, (expected + rate) * 4) > MAX_BYTES:
        raise SpeechFitError("Audio quá dài hoặc khung quá ngắn cho WSOLA.")
    if tempo == 1:
        return samples.copy()
    padded = np.pad(samples, (0, round(rate * .35)))
    command = [str(ffmpeg), "-hide_banner", "-loglevel", "error", "-nostdin", "-threads", "1",
               "-filter_threads", "1", "-f", "f32le", "-ar", str(rate), "-ac", "1", "-i", "pipe:0",
               "-af", f"atempo={tempo:.17g}", "-f", "f32le", "-ar", str(rate), "-ac", "1", "pipe:1"]
    # WSOLA is the quick path. Fall back promptly if FFmpeg stalls.
    timeout = max(1.0, min(3.0, len(samples) / rate * .25))
    try:
        process = subprocess.run(command, input=padded.astype("<f4", copy=False).tobytes(), capture_output=True,
                                 timeout=timeout,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.TimeoutExpired) as error:
        raise SpeechFitError(f"Không xử lý được WSOLA: {error}") from error
    if process.returncode or len(process.stdout) % 4:
        detail = process.stderr.decode("utf-8", errors="replace")[-800:]
        raise SpeechFitError(f"WSOLA không trả audio hợp lệ: {detail}")
    result = np.frombuffer(process.stdout, dtype="<f4")
    if len(result) < expected or not np.isfinite(result).all():
        raise SpeechFitError("WSOLA không khớp thời lượng an toàn.")
    suffix = result[expected:]
    if len(suffix) and float(np.max(np.abs(suffix))) > 1e-5:
        raise SpeechFitError("WSOLA còn tín hiệu ngoài khung; giữ lời bằng bộ R3.")
    return result[:expected].copy()
