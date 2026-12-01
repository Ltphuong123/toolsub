"""Constant-gain true-peak protection for exported mono speech.

This is a peak safety guard, not a limiter or a treatment for time-stretch
artefacts. Four-times interpolation is measured in bounded source chunks;
overlapping context keeps filter edges out of each chunk's measured interior.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.signal import firwin, resample_poly


_OVERSAMPLE = 4
_MAX_CHUNK_FRAMES = 48_000
_CONTEXT_FRAMES = 96
_SAFETY_DB = .02
# The same Kaiser FIR as scipy's default upsampling by four. Reuse its taps
# for every block and bound the maximum gain of each interpolation phase.
_FIR = firwin(20 * _OVERSAMPLE + 1, 1 / _OVERSAMPLE, window=("kaiser", 5.0))
_INTERPOLATION_BOUND = max(1.0, *(
    float(np.sum(np.abs(_FIR[phase::_OVERSAMPLE]))) * _OVERSAMPLE
    for phase in range(_OVERSAMPLE)
)) * (1.0 + 1e-12)
_FLOAT32_EPS = float(np.finfo(np.float32).eps)
_FLOAT32_TINY = float(np.finfo(np.float32).tiny)


def _audio(samples, sample_rate):
    if (isinstance(sample_rate, (bool, np.bool_))
            or not isinstance(sample_rate, (int, np.integer))
            or not 8_000 <= sample_rate <= 192_000):
        raise ValueError("True-peak protection requires a sample rate from 8,000 to 192,000 Hz.")
    try:
        values = np.asarray(samples, dtype=np.float32)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("True-peak protection requires finite mono audio.") from error
    if values.ndim != 1 or not values.size:
        raise ValueError("True-peak protection requires nonempty mono audio.")
    return values


def _measure(samples, sample_rate):
    peak = 0.0
    chunk_frames = min(int(sample_rate), _MAX_CHUNK_FRAMES)
    for first in range(0, len(samples), chunk_frames):
        last = min(first + chunk_frames, len(samples))
        left, right = max(0, first - _CONTEXT_FRAMES), min(len(samples), last + _CONTEXT_FRAMES)
        block = samples[left:right]
        if not np.isfinite(block).all():
            raise ValueError("True-peak protection requires finite mono audio.")
        block_peak = float(np.max(np.abs(block)))
        # An FIR phase cannot exceed its absolute tap sum times the input
        # peak. Quiet blocks that cannot change the answer need no filtering.
        if block_peak * _INTERPOLATION_BOUND <= peak:
            continue
        sample_peak = float(np.max(np.abs(samples[first:last])))
        peak = max(peak, sample_peak)
        # Float64 keeps peak measurement independent of float32 interpolation
        # rounding. Context is far wider than the default polyphase FIR span.
        interpolated = resample_poly(block.astype(np.float64), _OVERSAMPLE, 1, window=_FIR, padtype="constant")
        offset = (first - left) * _OVERSAMPLE
        interior = interpolated[offset:offset + (last - first) * _OVERSAMPLE]
        peak = max(peak, float(np.max(np.abs(interior))))
    return peak


def measure_true_peak(samples, sample_rate):
    """Return the larger sample/four-times-interpolated peak, in linear units."""
    values = _audio(samples, sample_rate)
    return _measure(values, sample_rate)


def _gain_at_most(value):
    gain = np.float32(value)
    if float(gain) > value:
        gain = np.nextafter(gain, np.float32(0))
    return gain


def attenuate_true_peak(samples, sample_rate, ceiling_db=-1.0):
    """Return ``(float32_audio, constant_gain, source_true_peak)``.

    The ceiling is in dBTP, from -120 to 0. Quiet audio and silence are copied
    exactly. Only attenuation is applied, using one gain for the entire array;
    no limiting, EQ, per-cue adjustment, or amplification occurs. An additional
    0.02 dB margin protects final PCM quantization when attenuation is needed.

    Every interpolation allocation covers at most one source second (48,000
    frames maximum) plus 96 input frames of context per side. The only full-size
    additional array is the output copy. A second measurement is needed only
    if the upper bound after scaling cannot verify the ceiling.
    """
    if (isinstance(ceiling_db, (bool, np.bool_))
            or not isinstance(ceiling_db, (int, float, np.integer, np.floating))):
        raise ValueError("The true-peak ceiling must be a finite value from -120 to 0 dBTP.")
    try:
        ceiling_db = float(ceiling_db)
    except (ValueError, TypeError, OverflowError) as error:
        raise ValueError("The true-peak ceiling must be a finite value from -120 to 0 dBTP.") from error
    if not math.isfinite(ceiling_db) or not -120 <= ceiling_db <= 0:
        raise ValueError("The true-peak ceiling must be a finite value from -120 to 0 dBTP.")
    values = _audio(samples, sample_rate)
    source_peak = _measure(values, sample_rate)
    ceiling = 10.0 ** (ceiling_db / 20.0)
    if source_peak <= ceiling:
        return values.copy(), 1.0, source_peak

    safety = 10.0 ** (-_SAFETY_DB / 20.0)
    gain = _gain_at_most(min(1.0, ceiling / source_peak * safety))
    output = np.empty_like(values)
    np.multiply(values, gain, out=output)
    # Linear interpolation scales with the gain, plus the rounding error of
    # the float32 multiply. Bound that error through the FIR before deciding
    # whether another pass over the file is needed.
    ideal_peak = source_peak * float(gain)
    rounding_bound = (_FLOAT32_EPS * ideal_peak + _FLOAT32_TINY) * _INTERPOLATION_BOUND
    if ideal_peak * (1.0 + 1e-12) + rounding_bound <= ceiling:
        return output, float(gain), source_peak
    measured = _measure(output, sample_rate)
    if measured > ceiling:
        # Recompute from the untouched original, preserving a single gain and
        # avoiding accumulated scaling if unusual float32 rounding overshoots.
        gain = _gain_at_most(float(gain) * ceiling / measured * safety)
        np.multiply(values, gain, out=output)
        if _measure(output, sample_rate) > ceiling:
            raise ValueError("Could not safely apply the requested true-peak ceiling.")
    return output, float(gain), source_peak
