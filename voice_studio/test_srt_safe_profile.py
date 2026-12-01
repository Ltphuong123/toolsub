"""Regression coverage for offline R3 and its legacy mode alias."""
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from voice_studio import srt_audio as srt
from voice_studio import speech_speed


RATE = 48000


def voice_like(seconds=.45):
    t = np.arange(round(seconds * RATE), dtype=np.float64) / RATE
    envelope = .8 + .2 * np.cos(2 * np.pi * 2.7 * t)
    return (envelope * (.14 * np.cos(2 * np.pi * 180 * t)
                        + .05 * np.cos(2 * np.pi * 360 * t)
                        + .02 * np.cos(2 * np.pi * 540 * t))).astype(np.float32)


def fixture():
    return np.concatenate([voice_like(), np.full(round(.22 * RATE), .00012, np.float32), voice_like()])


def cue_for(audio, ratio):
    start_ms = 1125
    window_ms = round(len(audio) / RATE / ratio * 1000)
    end_ms = start_ms + window_ms
    stamp = lambda value: f"00:00:{value // 1000:02},{value % 1000:03}"
    return srt.parse_srt(f"1\n{stamp(start_ms)} --> {stamp(end_ms)}\nLời thoại nguyên vẹn.").cues[0]


class SafeProfileUnityTests(unittest.TestCase):
    def test_unity_retains_source_and_timestamps_without_stretching(self):
        audio = fixture()
        original = audio.copy()
        cue = cue_for(audio, .5)
        with patch.object(srt, "_stretch_cue") as stretch:
            for method in ("speech", "r3"):
                prepared = srt.fit_cue_audio(audio, RATE, cue, tempo_method=method)
                np.testing.assert_array_equal(prepared.samples, original)
                self.assertEqual(prepared.tempo, 1)
                self.assertEqual(prepared.start_sample, cue.start_ms * 48)
                self.assertEqual(prepared.end_sample, prepared.start_sample + len(audio))
                self.assertLessEqual(prepared.end_sample, cue.end_ms * 48)
        stretch.assert_not_called()
        np.testing.assert_array_equal(audio, original)


class RealSafeR3ProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            speech_speed.find_rubberband()
        except speech_speed.RubberBandUnavailable as error:
            raise unittest.SkipTest(str(error))

    def test_safe_profile_preserves_direct_r3_waveform_except_short_boundary_ramps(self):
        audio = fixture()
        original = audio.copy()
        for ratio in (1.05, 1.5, 1.9, 2.5):
            cue = cue_for(audio, ratio)
            with self.subTest(ratio=ratio):
                protected = srt.fit_cue_audio(audio, RATE, cue, tempo_method="speech")
                # Use the independent CLI baseline to verify that fitting
                # preserves every source frame, including the internal gap.
                baseline = speech_speed.stretch_speech(audio, RATE, protected.tempo)
                self.assertEqual(protected.silence_removed_ms, 0)
                self.assertEqual(len(protected.samples), len(baseline))
                edge = round(.002 * RATE)
                np.testing.assert_array_equal(protected.samples[edge:-edge], baseline[edge:-edge])
                changed = np.flatnonzero(protected.samples != baseline)
                self.assertTrue(np.all((changed < edge) | (changed >= len(baseline) - edge)))
                self.assertLessEqual(float(np.max(abs(protected.samples))), float(np.max(abs(baseline))))
                self.assertEqual(protected.start_sample, cue.start_ms * 48)
                self.assertEqual(protected.end_sample, protected.start_sample + len(baseline))
                self.assertEqual(protected.engine, "rubberband-r3-speech")
                self.assertLessEqual(protected.end_sample, cue.end_ms * 48)
                self.assertTrue(np.isfinite(protected.samples).all())
        np.testing.assert_array_equal(audio, original)

    def test_safe_profile_and_legacy_alias_use_one_real_pass_without_a_time_map(self):
        audio = fixture()
        cue = cue_for(audio, 1.9)
        original_run = subprocess.run
        with patch.object(speech_speed.subprocess, "run", wraps=original_run) as run:
            for method in ("speech", "r3"):
                before = run.call_count
                prepared = srt.fit_cue_audio(audio, RATE, cue, tempo_method=method)
                self.assertGreater(prepared.tempo, 1)
                self.assertEqual(prepared.engine, "rubberband-r3-speech")
                self.assertEqual(run.call_count, before + 1)
                command = run.call_args.args[0]
                self.assertIn("--fine", command)
                self.assertNotIn("--timemap", command)
                self.assertNotIn("--realtime", command)

    def test_safe_export_matches_the_direct_r3_and_edge_guard_reference(self):
        audio = fixture() * 6
        cue = cue_for(audio, 1.5)
        # The high-level float source exercises constant attenuation at export.
        self.assertGreater(float(np.max(np.abs(audio))), 1)
        protected = srt.fit_cue_audio(audio, RATE, cue, tempo_method="speech")
        from voice_studio.audio_edges import smooth_stretched_edges
        baseline = smooth_stretched_edges(speech_speed.stretch_speech(audio, RATE, protected.tempo), RATE)
        with tempfile.TemporaryDirectory() as directory:
            path_a, path_b = Path(directory) / "speech.wav", Path(directory) / "offline.wav"
            srt.export_audio(path_a, protected.samples, "wav", true_peak_ceiling_db=-1)
            srt.export_audio(path_b, baseline, "wav", true_peak_ceiling_db=-1)
            actual, actual_rate = sf.read(path_a, dtype="float32")
            reference, reference_rate = sf.read(path_b, dtype="float32")
            self.assertEqual((actual_rate, reference_rate), (RATE, RATE))
            np.testing.assert_array_equal(actual, reference)
            self.assertEqual(len(actual), len(protected.samples))


if __name__ == "__main__":
    unittest.main()
