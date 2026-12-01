import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
from numpy.testing import assert_array_equal

from voice_studio import speech_speed as speed


def tone(seconds=1.0, sample_rate=48000, frequency=220, amplitude=.2):
    return (np.sin(np.arange(round(seconds * sample_rate)) * (2 * np.pi * frequency / sample_rate)) * amplitude).astype(np.float32)


class DiscoveryTests(unittest.TestCase):
    def test_explicit_environment_path_and_bundled_binary_discovery(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            executable = root / "tools" / "rubberband-4.0.0" / "rubberband.exe"
            executable.parent.mkdir(parents=True)
            executable.touch()
            self.assertEqual(speed.find_rubberband(executable), str(executable.resolve()))
            with patch.dict(os.environ, {"VOICE_STUDIO_RUBBERBAND": str(executable)}):
                self.assertEqual(speed.find_rubberband(), str(executable.resolve()))
            with patch.dict(os.environ, {"VOICE_STUDIO_RUBBERBAND": ""}), patch.object(speed, "_ROOT", root), patch.object(speed.shutil, "which", return_value=None):
                self.assertEqual(speed.find_rubberband(), str(executable.resolve()))
                with patch.object(speed.shutil, "which", return_value="old-system-rubberband.exe"):
                    self.assertEqual(speed.find_rubberband(), str(executable.resolve()))
                executable.unlink()
                with self.assertRaises(speed.RubberBandUnavailable):
                    speed.find_rubberband()


class StretchSafetyTests(unittest.TestCase):
    def test_unity_is_an_exact_copy_without_external_processing(self):
        audio = tone(.1, amplitude=1.5)
        with patch.object(speed, "find_rubberband") as discover:
            output = speed.stretch_speech(audio, 48000, 1)
        discover.assert_not_called()
        self.assertIsNot(output, audio)
        assert_array_equal(output, audio)

    def test_power_of_two_headroom_single_offline_operation_and_temp_cleanup(self):
        original = tone(.1, amplitude=1.7)
        captured = []

        def runner(command, **kwargs):
            captured.append(command)
            source = Path(kwargs["cwd"]) / command[-2]
            output = Path(kwargs["cwd"]) / command[-1]
            incoming, rate = sf.read(source, dtype="float32")
            self.assertEqual(sf.info(source).subtype, "FLOAT")
            self.assertLessEqual(np.max(abs(incoming)), .125)
            nonzero = abs(original) > .1
            ratio = original[nonzero] / incoming[nonzero]
            assert_array_equal(ratio, 16)
            self.assertEqual(kwargs["stdin"], subprocess.DEVNULL)
            sf.write(output, np.repeat(incoming, 2), rate, subtype="FLOAT")
            return subprocess.CompletedProcess(command, 0, stderr=b"")

        with tempfile.TemporaryDirectory() as directory:
            with patch.object(speed, "find_rubberband", return_value="rubberband.exe"), patch.object(speed.subprocess, "run", side_effect=runner):
                result = speed.stretch_speech(original, 48000, .5, temp_root=directory)
            self.assertEqual(list(Path(directory).iterdir()), [])
        self.assertEqual(len(captured), 1)
        self.assertIn("--fine", captured[0])
        self.assertIn("--ignore-clipping", captured[0])
        self.assertIn("--no-threads", captured[0])
        self.assertNotIn("--realtime", captured[0])
        self.assertNotIn("--window-short", captured[0])
        assert_array_equal(result, np.repeat(original, 2))
        self.assertGreater(np.max(abs(result)), 1)  # preserve float peaks for final export

    def test_processing_error_timeout_and_missing_output_fail_without_retry(self):
        for outcome in [
            subprocess.CompletedProcess([], 2, stderr=b"Unsupported --fine"),
            subprocess.TimeoutExpired(["rubberband"], 30),
            OSError("Cannot execute binary"),
            subprocess.CompletedProcess([], 0, stderr=b""),
        ]:
            with self.subTest(outcome=outcome), tempfile.TemporaryDirectory() as directory:
                patch_args = {"side_effect": outcome} if isinstance(outcome, Exception) else {"return_value": outcome}
                with patch.object(speed, "find_rubberband", return_value="rubberband.exe"), patch.object(speed.subprocess, "run", **patch_args) as run:
                    with self.assertRaises(speed.SpeechSpeedError):
                        speed.stretch_speech(tone(.1), 48000, 1.15, temp_root=directory)
                self.assertEqual(run.call_count, 1)
                self.assertFalse(list(Path(directory).iterdir()))

    def test_malformed_misaligned_or_clamped_results_are_never_accepted(self):
        for failure in ["rate", "channels", "subtype", "length", "nan", "clamped"]:
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as directory:
                def runner(command, **kwargs):
                    samples = np.full(4800, .1, dtype=np.float32)
                    rate = 24000 if failure == "rate" else 48000
                    subtype = "PCM_16" if failure == "subtype" else "FLOAT"
                    if failure == "channels":
                        samples = np.column_stack([samples, samples])
                    elif failure == "length":
                        samples = samples[:-2]
                    elif failure == "nan":
                        samples[0] = np.nan
                    elif failure == "clamped":
                        samples[0] = 1
                    sf.write(Path(kwargs["cwd"]) / command[-1], samples, rate, subtype=subtype)
                    return subprocess.CompletedProcess(command, 0, stderr=b"")
                with patch.object(speed, "find_rubberband", return_value="rubberband.exe"), patch.object(speed.subprocess, "run", side_effect=runner) as run:
                    with self.assertRaises(speed.SpeechSpeedError):
                        speed.stretch_speech(tone(.2), 48000, 2, temp_root=directory)
                self.assertEqual(run.call_count, 1)
                self.assertFalse(list(Path(directory).iterdir()))

    def test_invalid_input_and_memory_budget_are_checked_before_processing(self):
        for audio, rate, tempo, budget in [
            (np.empty(0), 48000, 1.15, 100000),
            (np.full(10, np.nan), 48000, 1.15, 100000),
            (np.full(10, np.inf), 48000, 1.15, 100000),
            (np.zeros((10, 2)), 48000, 1.15, 100000),
            (tone(.1), 0, 1.15, 100000),
            (tone(.1), 48000, float("inf"), 100000),
            (tone(.1), 48000, 0, 100000),
            (tone(.1), 48000, .5, 20000),
            (tone(.1), 48000, 1, 10),
            (tone(.1), 48000, 1e10, 100000),
        ]:
            with self.subTest(rate=rate, tempo=tempo, budget=budget), patch.object(speed.subprocess, "run") as run:
                with self.assertRaises(speed.SpeechSpeedError):
                    speed.stretch_speech(audio, rate, tempo, max_output_bytes=budget)
                run.assert_not_called()


class RealR3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.executable = speed.find_rubberband()
        except speed.RubberBandUnavailable as error:
            raise unittest.SkipTest(str(error))

    def test_pitch_sample_rate_float_precision_and_duration(self):
        for tempo in [.5, .85, 1.15, 2, 10 / 3]:
            with self.subTest(tempo=tempo):
                original = tone(1)
                output = speed.stretch_speech(original, 48000, tempo, executable=self.executable)
                self.assertEqual(output.dtype, np.float32)
                self.assertTrue(np.isfinite(output).all())
                self.assertEqual(len(output), int(np.floor(len(original) / tempo + .5)))
                spectrum = abs(np.fft.rfft(output * np.hanning(len(output))))
                peak = np.fft.rfftfreq(len(output), 1 / 48000)[np.argmax(spectrum)]
                self.assertAlmostEqual(peak, 220, delta=5)
                self.assertGreater(np.max(abs(output)), .1)
                # Float intermediates have not been quantized to 16-bit PCM.
                scaled = output[np.abs(output) > .01] * 32768
                self.assertGreater(np.mean(np.abs(scaled - np.round(scaled))), .05)

    def test_short_native_rate_and_longer_voice_like_signal(self):
        for seconds, rate, tempo in [(.101, 24000, 1.15), (3, 48000, .75)]:
            with self.subTest(seconds=seconds, rate=rate):
                t = np.arange(round(seconds * rate)) / rate
                envelope = .5 + .45 * np.sin(2 * np.pi * 3 * t)
                audio = (envelope * (.12 * np.sin(2 * np.pi * 150 * t) + .05 * np.sin(2 * np.pi * 300 * t))).astype(np.float32)
                with tempfile.TemporaryDirectory() as directory:
                    result = speed.stretch_speech(audio, rate, tempo, executable=self.executable, temp_root=directory)
                    self.assertFalse(list(Path(directory).iterdir()))
                self.assertEqual(len(result), int(np.floor(len(audio) / tempo + .5)))
                self.assertGreater(np.sqrt(np.mean(result ** 2)), .02)
                self.assertTrue(np.isfinite(result).all())

    def test_official_windows_cli_handles_unicode_and_spaces_in_temp_path(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / "giọng đọc có dấu"
            folder.mkdir()
            output = speed.stretch_speech(tone(.2), 48000, 1.15, executable=self.executable, temp_root=folder)
            self.assertEqual(len(output), int(np.floor(9600 / 1.15 + .5)))
            self.assertFalse(list(folder.iterdir()))


if __name__ == "__main__":
    unittest.main()
