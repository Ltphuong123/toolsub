"""Speech protection, exact timing, and single-pass R3 speech fitting."""
import subprocess
import unittest
from unittest.mock import patch

import numpy as np

from voice_studio import speech_fit as fit
from voice_studio import srt_audio as srt


def tone(seconds, level=.1):
    return (level * np.cos(2 * np.pi * 220 * np.arange(round(seconds * 48000)) / 48000)).astype(np.float32)


class InternalPausesPreservedTests(unittest.TestCase):
    def test_overlong_cue_passes_full_internal_pause_to_one_uniform_stretch(self):
        source = np.concatenate([tone(.4), np.zeros(19200, np.float32), tone(.4)])
        original = source.copy()
        cue = srt.parse_srt("00:00:00,250 --> 00:00:01,050\nSpeech").cues[0]
        with patch.object(srt, "_rubberband", return_value=tone(.8)) as stretch:
            prepared = srt.fit_cue_audio(source, 48000, cue)
        stretch.assert_called_once()
        np.testing.assert_array_equal(stretch.call_args.args[0], original)
        self.assertAlmostEqual(stretch.call_args.args[1], 1.5)
        self.assertEqual(prepared.silence_removed_ms, 0)
        self.assertEqual((prepared.start_sample, prepared.end_sample), (12000, 50400))
        np.testing.assert_array_equal(source, original)

    def test_fitting_cue_retains_internal_pause_bit_for_bit(self):
        source = np.concatenate([tone(.2), np.zeros(19200, np.float32), tone(.2)])
        cue = srt.parse_srt("00:00:00,250 --> 00:00:01,250\nSpeech").cues[0]
        with patch.object(srt, "_rubberband") as stretch:
            prepared = srt.fit_cue_audio(source, 48000, cue)
        stretch.assert_not_called()
        np.testing.assert_array_equal(prepared.samples, source)


class WsolaSafetyTests(unittest.TestCase):
    def test_moderate_compression_uses_wsola_when_the_end_is_quiet(self):
        source = np.concatenate([tone(1.15), np.zeros(4800, np.float32)])
        cue = srt.parse_srt("00:00:00,250 --> 00:00:01,250\nSpeech").cues[0]
        with patch.object(srt, "stretch_wsola", return_value=tone(1)) as wsola, \
                patch.object(srt, "_rubberband") as r3:
            prepared = srt.fit_cue_audio(source, 48000, cue, ffmpeg="ffmpeg")
        wsola.assert_called_once()
        self.assertGreater(wsola.call_args.args[2], 1)
        r3.assert_not_called()
        self.assertEqual(prepared.engine, "wsola-speech")
        self.assertEqual((prepared.start_sample, prepared.end_sample), (12000, 60000))

    def test_unsafe_wsola_result_falls_back_to_r3_using_the_original_input(self):
        source = np.concatenate([tone(1.15), np.zeros(4800, np.float32)])
        with patch.object(srt, "stretch_wsola", side_effect=fit.SpeechFitError("overflow")) as wsola, \
                patch.object(srt, "_rubberband", return_value=tone(1)) as r3:
            _, engine = srt._stretch_cue(source, 1.25, "ffmpeg")
        wsola.assert_called_once()
        r3.assert_called_once_with(source, 1.25, "ffmpeg")
        self.assertEqual(engine, "rubberband-r3-speech")

    def test_larger_acceleration_uses_r3_even_with_a_quiet_end(self):
        source = np.concatenate([tone(1.15), np.zeros(4800, np.float32)])
        with patch.object(srt, "stretch_wsola") as wsola, \
                patch.object(srt, "_rubberband", return_value=tone(.8)) as r3:
            _, engine = srt._stretch_cue(source, 1.45, "ffmpeg")
        wsola.assert_not_called()
        r3.assert_called_once_with(source, 1.45, "ffmpeg")
        self.assertEqual(engine, "rubberband-r3-speech")

    def test_nonquiet_suffix_and_short_output_are_rejected_without_cutting(self):
        for output in [np.ones(48001, np.float32)*.1, np.zeros(47999, np.float32)]:
            with patch.object(fit.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, output.tobytes(), b"")):
                with self.assertRaises(fit.SpeechFitError):
                    fit.stretch_wsola(tone(1.5), 48000, 1.5, "ffmpeg")

    def test_speech_profile_uses_r3_once_without_wsola(self):
        cue = srt.parse_srt("00:00:00,000 --> 00:00:01,000\nSpeech").cues[0]
        with patch.object(srt, "stretch_wsola") as wsola, patch.object(srt, "_rubberband", return_value=tone(1)) as r3:
            result = srt.fit_cue_audio(tone(1.5), 48000, cue, tempo_method="speech", ffmpeg="ffmpeg")
        self.assertEqual(result.engine, "rubberband-r3-speech")
        self.assertEqual(result.tempo, 1.5)
        wsola.assert_not_called()
        self.assertEqual(r3.call_count, 1)

    def test_more_than_two_goes_directly_to_r3(self):
        cue = srt.parse_srt("00:00:00,000 --> 00:00:00,500\nSpeech").cues[0]
        with patch.object(srt, "stretch_wsola") as wsola, patch.object(srt, "_rubberband", return_value=tone(.5)):
            result = srt.fit_cue_audio(tone(1.5), 48000, cue, tempo_method="speech")
        self.assertEqual(result.engine, "rubberband-r3-speech")
        wsola.assert_not_called()

    def test_real_wsola_preserves_pitch_and_exact_duration_at_both_ratios(self):
        try:
            ffmpeg = srt.find_ffmpeg()
        except srt.SrtError as error:
            self.skipTest(str(error))
        audio = np.concatenate([tone(1), np.zeros(9600, np.float32)])
        for tempo in [.75, 1.5]:
            with self.subTest(tempo=tempo):
                result = fit.stretch_wsola(audio, 48000, tempo, ffmpeg)
                self.assertEqual(len(result), round(len(audio)/tempo))
                spectrum = abs(np.fft.rfft(result * np.hanning(len(result))))
                frequency = np.fft.rfftfreq(len(result), 1/48000)[np.argmax(spectrum)]
                self.assertAlmostEqual(frequency, 220, delta=3)

    def test_invalid_and_excessive_inputs_fail_before_subprocess(self):
        with patch.object(fit.subprocess, "run") as process:
            for tempo in [.49, 2.01, float("nan")]:
                with self.assertRaises(fit.SpeechFitError):
                    fit.stretch_wsola(tone(.1), 48000, tempo, "ffmpeg")
            with patch.object(fit, "MAX_BYTES", 10), self.assertRaises(fit.SpeechFitError):
                fit.stretch_wsola(tone(.1), 48000, 1.1, "ffmpeg")
            process.assert_not_called()


if __name__ == "__main__":
    unittest.main()
