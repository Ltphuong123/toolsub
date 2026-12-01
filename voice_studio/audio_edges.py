"""Small, conditional edge fades for already-stretched mono speech.

This helper leaves duration and interior samples unchanged and applies no
global gain or EQ. It only softens a meaningful discontinuity at cue boundaries.
The caller decides which cues need processing; natural 1x cues can bypass it.
"""
from __future__ import annotations

import numpy as np


_MAX_FADE_SECONDS = .002
_LOCAL_WINDOW_SECONDS = .010
_MIN_EDGE_LEVEL = 1e-4
_RELATIVE_EDGE_LEVEL = .002


def smooth_stretched_edges(audio: np.ndarray, rate: int) -> np.ndarray:
    """Return float32 samples with only significant nonzero edges faded.

    A half-cosine fade spans at most 2 ms at each selected edge and at most a
    quarter of very short audio. Already quiet/zero boundaries are untouched.
    The input is never modified. If neither edge needs a fade, an existing
    float32 input may be returned directly; callers must not assume ownership.
    """
    if (isinstance(rate, (bool, np.bool_))
            or not isinstance(rate, (int, np.integer)) or not 8000 <= rate <= 192000):
        raise ValueError("Tần số lấy mẫu để làm êm biên câu không hợp lệ.")
    if np.iscomplexobj(audio):
        raise ValueError("Audio để làm êm biên câu phải là tín hiệu mono thực.")
    try:
        samples = np.asarray(audio, dtype=np.float32)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Audio để làm êm biên câu không hợp lệ.") from error
    if samples.ndim != 1 or not samples.size or not np.isfinite(samples).all():
        raise ValueError("Audio để làm êm biên câu phải là mono hữu hạn, không rỗng.")

    frames = min(round(rate * _MAX_FADE_SECONDS), len(samples) // 4)
    # A one/two-sample ramp would only move the same step inside a tiny clip.
    # Leave such fragments intact rather than pretending they can be faded.
    if frames < 4:
        return samples
    window = min(len(samples), max(frames, round(rate * _LOCAL_WINDOW_SECONDS)))
    first_limit = max(_MIN_EDGE_LEVEL, float(np.max(np.abs(samples[:window]))) * _RELATIVE_EDGE_LEVEL)
    last_limit = max(_MIN_EDGE_LEVEL, float(np.max(np.abs(samples[-window:]))) * _RELATIVE_EDGE_LEVEL)
    fade_first = abs(float(samples[0])) > first_limit
    fade_last = abs(float(samples[-1])) > last_limit
    if not fade_first and not fade_last:
        return samples

    weights = ((1.0 - np.cos(np.linspace(0.0, np.pi, frames))) * .5).astype(np.float32)
    # Endpoints are exact even if a platform's cosine rounding differs.
    weights[0], weights[-1] = 0.0, 1.0
    result = samples.copy()
    if fade_first:
        result[:frames] *= weights
    if fade_last:
        result[-frames:] *= weights[::-1]
    return result
