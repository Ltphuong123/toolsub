"""Conditional anti-click fades leave timing and the speech interior intact."""
import unittest

import numpy as np

from voice_studio.audio_edges import smooth_stretched_edges


RATE = 48000
FADE = round(.002 * RATE)


class StretchedEdgeTests(unittest.TestCase):
    def test_abrupt_edges_are_softened_without_touching_the_interior_or_input(self):
        source = np.sin(np.arange(4800) * .04).astype(np.float32) * .2
        source[:200], source[-200:] = .3, -.25
        original = source.copy()
        output = smooth_stretched_edges(source, RATE)
        self.assertEqual(output.dtype, np.float32)
        self.assertEqual(len(output), len(source))
        self.assertEqual(float(output[0]), 0)
        self.assertEqual(float(output[-1]), 0)
        np.testing.assert_array_equal(output[FADE:-FADE], original[FADE:-FADE])
        np.testing.assert_array_equal(source, original)
        self.assertLessEqual(float(np.max(np.abs(output))), float(np.max(np.abs(source))))
        # The boundary jump becomes a distributed ramp instead of merely
        # moving a full-amplitude step one sample into the cue.
        self.assertLess(float(np.max(np.abs(np.diff(np.r_[0, output[:FADE + 2]])))), .01)
        self.assertLess(float(np.max(np.abs(np.diff(np.r_[output[-FADE - 2:], 0])))), .01)

    def test_already_zero_edges_preserve_the_entire_waveform(self):
        source = np.sin(np.arange(4800) * .04).astype(np.float32) * .2
        source[0] = source[-1] = 0
        output = smooth_stretched_edges(source, RATE)
        self.assertIs(output, source)
        np.testing.assert_array_equal(output, source)

    def test_each_edge_is_selected_independently(self):
        for first, last in ((.2, 0.), (0., -.2)):
            with self.subTest(first=first, last=last):
                source = np.full(4800, .2, np.float32)
                source[0], source[-1] = first, last
                output = smooth_stretched_edges(source, RATE)
                if first:
                    self.assertEqual(float(output[0]), 0)
                    np.testing.assert_array_equal(output[-FADE:], source[-FADE:])
                else:
                    np.testing.assert_array_equal(output[:FADE], source[:FADE])
                    self.assertEqual(float(output[-1]), 0)
                np.testing.assert_array_equal(output[FADE:-FADE], source[FADE:-FADE])

    def test_quiet_and_relative_low_level_edges_are_not_amplified_or_faded(self):
        quiet = np.full(4800, .00008, np.float32)
        np.testing.assert_array_equal(smooth_stretched_edges(quiet, RATE), quiet)
        source = np.full(4800, .2, np.float32)
        source[0], source[-1] = .0002, -.0002
        np.testing.assert_array_equal(smooth_stretched_edges(source, RATE), source)

    def test_short_audio_keeps_an_untouched_central_half_and_exact_length(self):
        source = np.full(40, .3, np.float32)
        output = smooth_stretched_edges(source, RATE)
        self.assertEqual(len(output), 40)
        np.testing.assert_array_equal(output[10:30], source[10:30])
        self.assertEqual(float(output[0]), 0)
        self.assertEqual(float(output[-1]), 0)
        for size in (3, 8, 12):
            tiny = np.full(size, .1, np.float32)
            np.testing.assert_array_equal(smooth_stretched_edges(tiny, RATE), tiny)

    def test_readonly_and_float64_sources_are_never_modified(self):
        source = np.full(4800, .25, np.float64)
        original = source.copy()
        source.flags.writeable = False
        output = smooth_stretched_edges(source, RATE)
        self.assertEqual(output.dtype, np.float32)
        self.assertEqual(float(output[0]), 0)
        np.testing.assert_array_equal(source, original)

    def test_invalid_input_is_rejected(self):
        cases = (([], RATE), ([np.nan], RATE), ([np.inf], RATE), ([[.1, .2]], RATE),
                 (np.array([1j]), RATE), ([.1], True), ([.1], 0), ([.1], 48000.), ([.1], "48000"))
        for source, rate in cases:
            with self.subTest(source=source, rate=rate), self.assertRaises(ValueError):
                smooth_stretched_edges(source, rate)


if __name__ == "__main__":
    unittest.main()
