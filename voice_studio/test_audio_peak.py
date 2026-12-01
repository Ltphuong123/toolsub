"""Bounded interpolation and uniform-gain export peak safety checks."""
import unittest
import io
from unittest.mock import patch

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from voice_studio import audio_peak as peak


def reference_peak(audio):
    values = np.asarray(audio, dtype=np.float64)
    return max(float(np.max(abs(values))), float(np.max(abs(resample_poly(values, 4, 1)))))


class TruePeakTests(unittest.TestCase):
    def test_intersample_peak_is_caught_even_when_sample_peaks_fit(self):
        rate = 48000
        phase = np.arange(12000) * (np.pi / 2) + np.pi / 4
        source = (1.25 * np.sin(phase)).astype(np.float32)
        ceiling = 10 ** (-1 / 20)
        self.assertLess(float(np.max(abs(source))), ceiling)
        self.assertGreater(reference_peak(source), 1.2)
        original = source.copy()
        output, gain, measured = peak.attenuate_true_peak(source, rate)
        self.assertLess(gain, 1)
        self.assertAlmostEqual(measured, reference_peak(source), places=12)
        self.assertLessEqual(reference_peak(output), ceiling)
        buffer = io.BytesIO()
        sf.write(buffer, output, rate, format="WAV", subtype="PCM_16")
        buffer.seek(0)
        quantized, _ = sf.read(buffer, dtype="float32")
        self.assertLessEqual(reference_peak(quantized), ceiling)
        np.testing.assert_array_equal(source, original)
        np.testing.assert_array_equal(output, source * np.float32(gain))

    def test_chunk_boundary_transients_match_full_interpolation(self):
        source = np.zeros(2 * peak._MAX_CHUNK_FRAMES + 231, np.float32)
        for center in (peak._MAX_CHUNK_FRAMES - 1, 2 * peak._MAX_CHUNK_FRAMES):
            source[center - 2:center + 3] = [-.8, 1.1, 1.0, -.9, .4]
        self.assertAlmostEqual(peak.measure_true_peak(source, 48000), reference_peak(source), places=12)
        output, gain, _ = peak.attenuate_true_peak(source, 48000)
        self.assertLessEqual(reference_peak(output), 10 ** (-1 / 20))
        np.testing.assert_array_equal(output, source * np.float32(gain))
        self.assertEqual(np.count_nonzero(output), np.count_nonzero(source))

    def test_one_constant_gain_preserves_waveform_and_rms_without_clipping(self):
        rng = np.random.default_rng(19)
        source = rng.normal(0, .42, 65000).astype(np.float32)
        original = source.copy()
        output, gain, _ = peak.attenuate_true_peak(source, 48000, -2)
        np.testing.assert_array_equal(source, original)
        np.testing.assert_array_equal(output, source * np.float32(gain))
        self.assertAlmostEqual(np.sqrt(np.mean(output.astype(np.float64) ** 2)) /
                               np.sqrt(np.mean(source.astype(np.float64) ** 2)), gain, places=7)
        self.assertLessEqual(reference_peak(output), 10 ** (-2 / 20))
        self.assertLess(np.max(abs(output)), 10 ** (-2 / 20))
        self.assertGreater(len(np.unique(output[abs(output) > np.max(abs(output)) * .7])), 3)

    def test_silence_and_quiet_audio_are_exact_copies_without_amplification(self):
        for source in (np.zeros(90000, np.float32), np.sin(np.arange(8000) * .03).astype(np.float32) * .1):
            with self.subTest(silent=not np.any(source)):
                output, gain, measured = peak.attenuate_true_peak(source, 48000)
                self.assertIsNot(output, source)
                self.assertEqual(output.dtype, np.float32)
                self.assertEqual(gain, 1)
                self.assertLessEqual(measured, 10 ** (-1 / 20))
                np.testing.assert_array_equal(output, source)
        with patch.object(peak, "resample_poly") as interpolation:
            output, _, measured = peak.attenuate_true_peak(np.zeros(90000, np.float32), 48000)
            interpolation.assert_not_called()
            self.assertEqual(measured, 0)
            self.assertFalse(np.any(output))

    def test_interpolation_uses_bounded_blocks_and_one_pass_when_gain_is_safe(self):
        source = np.random.default_rng(8).normal(0, .5, 3 * peak._MAX_CHUNK_FRAMES + 512).astype(np.float32)
        sizes = []
        real_interpolation = peak.resample_poly

        def tracked(values, *args, **kwargs):
            sizes.append(len(values))
            return real_interpolation(values, *args, **kwargs)

        with patch.object(peak, "resample_poly", side_effect=tracked):
            output, _, _ = peak.attenuate_true_peak(source, 48000)
        self.assertGreater(len(sizes), 0)
        self.assertLessEqual(len(sizes), 4)
        self.assertLessEqual(max(sizes), peak._MAX_CHUNK_FRAMES + 2 * peak._CONTEXT_FRAMES)
        self.assertEqual(len(output), len(source))
        self.assertLessEqual(reference_peak(output), 10 ** (-1 / 20))

    def test_invalid_inputs_fail_and_zero_db_ceiling_is_safe(self):
        for value in (float("nan"), float("inf"), -121, 1, True, "-1", None, 1j, 10 ** 400):
            with self.subTest(ceiling=value), self.assertRaises(ValueError):
                peak.attenuate_true_peak(np.ones(100, np.float32), 48000, value)
        for source in ([], [[1, 2]], np.array([0, np.nan]), np.array([np.inf]), "invalid"):
            with self.subTest(source=str(source)), self.assertRaises(ValueError):
                peak.attenuate_true_peak(source, 48000)
        for rate in (0, 7999, 192001, True, 48000.0):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                peak.attenuate_true_peak(np.ones(100, np.float32), rate)
        source = np.array([1.2, -1.2, .7, -.2], np.float32)
        output, gain, _ = peak.attenuate_true_peak(source, 48000, 0)
        self.assertLess(gain, 1)
        self.assertLessEqual(reference_peak(output), 1)


if __name__ == "__main__":
    unittest.main()
