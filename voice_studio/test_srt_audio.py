import tempfile
import unittest
import subprocess
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
from numpy.testing import assert_array_equal

from voice_studio import srt_audio as srt


def tone(seconds=1.0, sample_rate=48000, frequency=220):
    return (np.sin(np.arange(round(seconds * sample_rate)) * (2 * np.pi * frequency / sample_rate)) * .12).astype(np.float32)


class SubtitleParsingTests(unittest.TestCase):
    def test_utf8_bom_optional_numbers_tags_and_source_reformat(self):
        source = (
            "\ufeff8\r\n00:00:04.000 --> 00:00:06.000\r\n<i>Đa tạ</i>\r\n{\\an8}sư phụ &amp; cứu mạng!\r\n\r\n"
            "00:00:00,066 --> 00:00:03,066\r\nLương thiện ư?\r\n\r\n"
            "19\r\n00:00:06,000 --> 00:00:07,000\r\n<i></i>{\\an8}\r\n"
        )
        document = srt.parse_srt(source.encode("utf-8"))
        self.assertEqual([cue.start_ms for cue in document.cues], [66, 4000])
        self.assertEqual(document.duration_ms, 6000)  # empty final cue is not audio
        self.assertIsNone(document.cues[0].index_line)
        self.assertEqual(document.cues[1].source_order, 1)
        self.assertEqual(document.cues[1].text, "Đa tạ sư phụ & cứu mạng!")
        formatted = document.formatted_srt()
        self.assertTrue(formatted.startswith("8\n00:00:04.000 --> 00:00:06.000\n"))
        self.assertIn("<i>Đa tạ</i> {\\an8}sư phụ &amp; cứu mạng!", formatted)
        self.assertIn("19\n00:00:06,000 --> 00:00:07,000\n<i></i>{\\an8}", formatted)

    def test_wrap_70_unicode_characters_without_changing_timing_or_indices(self):
        text = " ".join(["Tiếng Việt có dấu"] * 9) + " " + "ự" * 155
        document = srt.parse_srt(f"004\n 00:00:01,000 --> 00:00:05.000 \n{text}\n")
        lines = document.formatted_srt().splitlines()
        self.assertEqual(lines[:2], ["004", " 00:00:01,000 --> 00:00:05.000 "])
        self.assertTrue(all(len(line) <= 70 for line in lines[2:]))
        self.assertEqual("".join(" ".join(lines[2:]).split()), "".join(text.split()))
        self.assertEqual(len(srt.parse_srt(document.formatted_srt()).cues), 1)

    def test_repeated_dialogue_at_different_starts_remains_separate(self):
        document = srt.parse_srt("1\n00:00:00,000 --> 00:00:01,000\nCứu mạng!\n\n2\n00:00:01,000 --> 00:00:02,000\nCứu mạng!")
        self.assertEqual(len(document.cues), 2)
        self.assertEqual(document.cues[0].text, document.cues[1].text)

    def test_outer_whitespace_only_blank_lines_do_not_change_source_indentation(self):
        source = "\ufeff \t\r\n\t\r\n 004 \r\n  00:00:00,000 --> 00:00:01.000 \r\nXin chào\r\n \t\r\n\t"
        document = srt.parse_srt(source.encode("utf-8"))
        self.assertEqual(len(document.cues), 1)
        self.assertEqual(document.cues[0].index_line, " 004 ")
        self.assertEqual(document.cues[0].timestamp_line, "  00:00:00,000 --> 00:00:01.000 ")
        self.assertEqual(document.cues[0].text, "Xin chào")
        self.assertEqual(document.formatted_srt(), " 004 \n  00:00:00,000 --> 00:00:01.000 \nXin chào\n")
        without_number = srt.parse_srt(" \n 00:00:00,000 --> 00:00:01,000\nHello\n \n")
        self.assertIsNone(without_number.cues[0].index_line)
        self.assertTrue(without_number.formatted_srt().startswith(" 00:00:00,000"))

    def test_invalid_encoding_timings_empty_and_duplicate_starts_are_errors(self):
        for source in [
            b"\xff\xfeinvalid", "", "not an SRT", "1\n00:00:01,000 --> 00:00:01,000\nHello",
            "1\n00:00:03,000 --> 00:00:01,000\nHello", "00:61:00,000 --> 01:02:00,000\nHello",
            "00:00:00,000 --> 00:00:01,000\n<i></i>",
            "00:00:00,000 --> 00:00:01,000\nA\n\n00:00:00.000 --> 00:00:02,000\nB",
        ]:
            with self.subTest(source=source):
                with self.assertRaises(srt.SrtError):
                    srt.parse_srt(source)

    def test_html_breaks_and_ass_line_breaks_are_spoken_as_spaces(self):
        self.assertEqual(srt.spoken_text(r"<b>Xin</b><br>chào{\an8}\NViệt Nam"), "Xin chào Việt Nam")


class AudioTimelineTests(unittest.TestCase):
    def test_safe_r3_is_used_once_and_only_abrupt_edges_are_smoothed(self):
        document = srt.parse_srt("00:00:00,000 --> 00:00:00,500\nHello")
        output = tone(.5)
        with patch.object(srt, "stretch_speech", return_value=output) as stretch, patch.object(srt.subprocess, "run") as ffmpeg:
            prepared = srt.fit_cue_audio(tone(1), 48000, document.cues[0], speed=1.15, ffmpeg="missing-ffmpeg.exe")
        stretch.assert_called_once()
        self.assertEqual(stretch.call_args.args[1:], (48000, 2))
        self.assertEqual(len(prepared.samples), len(output))
        assert_array_equal(prepared.samples[:-96], output[:-96])
        self.assertEqual(prepared.samples[-1], 0)
        self.assertTrue(prepared.edge_smoothed)
        self.assertLessEqual(float(np.max(abs(prepared.samples))), float(np.max(abs(output))))
        self.assertEqual(prepared.tempo, 2)
        ffmpeg.assert_not_called()

    def test_missing_r3_and_processing_errors_fail_clearly_without_r2(self):
        document = srt.parse_srt("00:00:00,000 --> 00:00:01,000\nHello")
        for failure, message in [
            (srt.RubberBandUnavailable("not installed"), "Chưa cài Rubber Band R3"),
            (srt.SpeechSpeedError("unsafe output"), "Không căn được tốc độ SRT bằng Rubber Band R3"),
        ]:
            with self.subTest(failure=failure):
                with patch.object(srt, "stretch_speech", side_effect=failure) as stretch, patch.object(srt.subprocess, "run") as ffmpeg:
                    with self.assertRaisesRegex(srt.SrtError, message):
                        srt.fit_cue_audio(tone(.5), 48000, document.cues[0], speed=1.15)
                self.assertEqual(stretch.call_count, 1)
                ffmpeg.assert_not_called()

    def test_unity_fit_is_bit_identical_without_stretching(self):
        document = srt.parse_srt("00:00:00,125 --> 00:00:01,125\nHello")
        original = tone(.8)
        with patch.object(srt, "stretch_speech") as stretch, patch.object(srt.subprocess, "run") as ffmpeg:
            prepared = srt.fit_cue_audio(original, 48000, document.cues[0])
        self.assertEqual(prepared.tempo, 1)
        self.assertEqual(prepared.start_sample, 6000)
        self.assertEqual(prepared.samples.tobytes(), original.tobytes())
        stretch.assert_not_called()
        ffmpeg.assert_not_called()

    def test_only_needed_quiet_tail_is_removed_to_avoid_a_stretch(self):
        document = srt.parse_srt("00:00:00,250 --> 00:00:01,250\nHello")
        original = np.concatenate([np.full(44640, .08, np.float32), np.zeros(7200, np.float32)])
        source_copy = original.copy()
        baseline = srt.trim_tiny_silence(original)
        with patch.object(srt, "_rubberband") as stretch:
            prepared = srt.fit_cue_audio(original, 48000, document.cues[0])
        self.assertEqual(prepared.tempo, 1)
        self.assertEqual(prepared.engine, "unchanged")
        self.assertEqual(prepared.silence_removed_ms, 60)
        self.assertEqual((prepared.start_sample, prepared.end_sample), (12000, 60000))
        assert_array_equal(prepared.samples, baseline[:48000])
        assert_array_equal(prepared.samples[:44640], original[:44640])
        assert_array_equal(original, source_copy)
        timeline = srt.new_timeline(document)
        srt.place_cue(timeline, prepared)
        assert_array_equal(timeline[:12000], 0)
        assert_array_equal(timeline[12000:60000], prepared.samples)
        stretch.assert_not_called()

    def test_quiet_tail_trim_preserves_loud_or_quiet_final_words_and_padding(self):
        document = srt.parse_srt("00:00:00,000 --> 00:00:01,000\nHello")
        for final_level in (.05, .00002):
            with self.subTest(final_level=final_level):
                original = np.concatenate([np.full(45120, .12, np.float32),
                                           np.full(4800, final_level, np.float32),
                                           np.zeros(4800, np.float32)])
                source_copy = original.copy()
                with patch.object(srt, "_rubberband", return_value=tone(1)) as stretch:
                    prepared = srt.fit_cue_audio(original, 48000, document.cues[0])
                incoming, tempo, _ = stretch.call_args.args
                self.assertAlmostEqual(tempo, 1.06)
                self.assertAlmostEqual(prepared.tempo, 1.06)
                self.assertEqual(prepared.silence_removed_ms, 60)
                assert_array_equal(incoming[:49920], original[:49920])
                assert_array_equal(incoming[49920:], np.zeros(960, np.float32))
                assert_array_equal(original, source_copy)
                self.assertEqual(stretch.call_count, 1)
                self.assertEqual((prepared.start_sample, prepared.end_sample), (0, 48000))

    def test_already_fitting_tail_and_custom_slowdown_keep_the_previous_waveform(self):
        document = srt.parse_srt("00:00:00,000 --> 00:00:01,000\nHello")
        original = np.concatenate([np.full(24000, .08, np.float32), np.zeros(14400, np.float32)])
        baseline = srt.trim_tiny_silence(original)
        with patch.object(srt, "_trim_overflow_quiet_tail", side_effect=AssertionError("No overflow compression")), \
                patch.object(srt, "_rubberband") as stretch:
            prepared = srt.fit_cue_audio(original, 48000, document.cues[0])
        assert_array_equal(prepared.samples, baseline)
        self.assertEqual(prepared.silence_removed_ms, 0)
        stretch.assert_not_called()
        with patch.object(srt, "_trim_overflow_quiet_tail", side_effect=AssertionError("Keep deliberate slowdown")), \
                patch.object(srt, "_rubberband", return_value=tone(1)) as stretch:
            prepared = srt.fit_cue_audio(original, 48000, document.cues[0], speed=.5)
        assert_array_equal(stretch.call_args.args[0], baseline)
        self.assertAlmostEqual(prepared.tempo, .78)
        self.assertEqual(prepared.silence_removed_ms, 0)

    def test_tail_trim_stops_at_requested_speed_and_does_not_discard_extra_silence(self):
        document = srt.parse_srt("00:00:00,000 --> 00:00:01,000\nHello")
        original = np.concatenate([np.full(48000, .08, np.float32), np.zeros(16800, np.float32)])
        with patch.object(srt, "_rubberband", return_value=tone(1)) as stretch:
            prepared = srt.fit_cue_audio(original, 48000, document.cues[0], speed=1.25)
        self.assertAlmostEqual(prepared.tempo, 1.25)
        self.assertAlmostEqual(prepared.silence_removed_ms, 80)
        incoming = stretch.call_args.args[0]
        self.assertEqual(len(incoming), 60000)
        assert_array_equal(incoming, original[:60000])

    def test_gap_overlap_and_native_sample_rate_are_exact_without_mixing(self):
        document = srt.parse_srt(
            "1\n00:00:00,250 --> 00:00:02,000\nFirst\n\n2\n00:00:01,250 --> 00:00:03,000\nSecond"
        )
        timeline = srt.new_timeline(document)
        first = srt.fit_cue_audio(tone(.8, 24000), 24000, document.cues[0], document.cues[1].start_ms)
        second = srt.fit_cue_audio(tone(.5), 48000, document.cues[1])
        srt.place_cue(timeline, first)
        srt.place_cue(timeline, second)
        self.assertEqual(len(timeline), 3 * 48000)
        self.assertEqual(first.start_sample, 12000)
        self.assertEqual(first.window_duration, 1)
        self.assertEqual(second.start_sample, 60000)
        np.testing.assert_array_equal(timeline[:12000], 0)
        np.testing.assert_array_equal(timeline[first.end_sample:second.start_sample], 0)
        np.testing.assert_array_equal(timeline[second.end_sample:], 0)
        self.assertEqual(first.tempo, 1)
        with self.assertRaises(srt.SrtError):
            srt.place_cue(timeline, first)

    def test_edge_silence_removal_is_conservative_and_retains_quiet_speech(self):
        audio = np.concatenate([np.zeros(4800), tone(.1), np.zeros(4800)]).astype(np.float32)
        trimmed = srt.trim_tiny_silence(audio)
        self.assertEqual(len(audio) - len(trimmed), 2 * round(.020 * 48000))
        quiet = np.full(1000, .00002, dtype=np.float32)
        np.testing.assert_array_equal(srt.trim_tiny_silence(quiet), quiet)

    def test_rejects_silent_nonfinite_invalid_speed_and_memory_exhaustion(self):
        document = srt.parse_srt("00:00:00,000 --> 00:00:01,000\nHello")
        for audio in [np.zeros(4800), np.full(4, np.nan), np.full(4, np.inf), np.empty(0)]:
            with self.subTest(audio=audio):
                with self.assertRaises(srt.SrtError):
                    srt.fit_cue_audio(audio, 48000, document.cues[0])
        for speed in [.49, 2.01, float("nan")]:
            with self.assertRaises(srt.SrtError):
                srt.fit_cue_audio(tone(.1), 48000, document.cues[0], speed=speed)
        with self.assertRaises(srt.SrtError):
            srt.new_timeline(document, max_bytes=100)
        with self.assertRaises(srt.SrtError):
            srt.fit_cue_audio(tone(.1), 0, document.cues[0])
        short = srt.parse_srt("00:00:00,000 --> 00:00:00,001\nHello")
        with patch.object(srt, "stretch_speech") as stretch:
            with self.assertRaisesRegex(srt.SrtError, "100×"):
                srt.fit_cue_audio(tone(.2), 48000, short.cues[0])
            stretch.assert_not_called()

    def test_never_truncates_an_overlong_rubberband_result_or_runs_two_passes(self):
        document = srt.parse_srt("00:00:00,000 --> 00:00:00,500\nHello")
        with patch.object(srt, "_rubberband", return_value=tone(.6)) as rubberband:
            with self.assertRaisesRegex(srt.SrtError, "không cắt lời thoại"):
                srt.fit_cue_audio(tone(1), 48000, document.cues[0], speed=1.15)
            self.assertEqual(rubberband.call_count, 1)
            self.assertEqual(rubberband.call_args.args[1], 2)

    def test_only_tiny_sample_rounding_tail_may_be_removed(self):
        document = srt.parse_srt("00:00:00,000 --> 00:00:00,500\nHello")
        tail = np.concatenate([tone(.5), np.zeros(10, dtype=np.float32)])
        with patch.object(srt, "_rubberband", return_value=tail):
            prepared = srt.fit_cue_audio(tone(1), 48000, document.cues[0])
            self.assertEqual(len(prepared.samples), 24000)
        tail[-1] = .1
        with patch.object(srt, "_rubberband", return_value=tail):
            with self.assertRaises(srt.SrtError):
                srt.fit_cue_audio(tone(1), 48000, document.cues[0])


class RealAudioProcessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.ffmpeg = srt.find_ffmpeg()
        except srt.SrtError as error:
            raise unittest.SkipTest(str(error))

    def test_rubberband_single_pass_keeps_pitch_for_slow_and_faster_than_two(self):
        try:
            from voice_studio.speech_speed import find_rubberband
            find_rubberband()
        except srt.RubberBandUnavailable as error:
            self.skipTest(str(error))
        for speed, window_ms, expected_tempo in [(.5, 3000, .5), (1.15, 2000, 1.15), (1.0, 300, 10 / 3)]:
            with self.subTest(speed=speed, window_ms=window_ms):
                document = srt.parse_srt(f"00:00:00,000 --> 00:00:{window_ms // 1000:02},{window_ms % 1000:03}\nHello")
                with patch.object(srt, "_rubberband", wraps=srt._rubberband) as rubberband:
                    prepared = srt.fit_cue_audio(tone(1), 48000, document.cues[0], speed=speed, ffmpeg=self.ffmpeg)
                self.assertEqual(rubberband.call_count, 1)
                self.assertAlmostEqual(prepared.tempo, expected_tempo)
                self.assertLessEqual(len(prepared.samples), window_ms * 48)
                self.assertLessEqual(abs(len(prepared.samples) - round(48000 / expected_tempo)), 1)
                spectrum = abs(np.fft.rfft(prepared.samples * np.hanning(len(prepared.samples))))
                peak_frequency = np.fft.rfftfreq(len(prepared.samples), 1 / 48000)[np.argmax(spectrum)]
                self.assertAlmostEqual(peak_frequency, 220, delta=5)
                self.assertEqual(prepared.extra_speedup, expected_tempo > speed)

    def test_r3_overlapping_cues_keep_original_start_end_and_silent_gaps(self):
        try:
            from voice_studio.speech_speed import find_rubberband
            find_rubberband()
        except srt.RubberBandUnavailable as error:
            self.skipTest(str(error))
        document = srt.parse_srt("00:00:00,250 --> 00:00:02,000\nFirst\n\n00:00:01,000 --> 00:00:03,000\nSecond")
        timeline = srt.new_timeline(document)
        first = srt.fit_cue_audio(tone(1.5), 48000, document.cues[0], document.cues[1].start_ms)
        second = srt.fit_cue_audio(tone(.5), 48000, document.cues[1], speed=1.15)
        self.assertEqual(first.tempo, 2)
        self.assertEqual(first.start_sample, 12000)
        self.assertEqual(first.end_sample, 48000)
        self.assertEqual(second.start_sample, 48000)
        srt.place_cue(timeline, first)
        srt.place_cue(timeline, second)
        self.assertEqual(len(timeline), 144000)
        assert_array_equal(timeline[:12000], 0)
        assert_array_equal(timeline[second.end_sample:], 0)

    def test_safe_lossless_export_is_byte_identical_to_original_pcm16_quantization(self):
        document = srt.parse_srt("00:00:00,000 --> 00:00:01,000\nHello")
        original = tone(1)
        original[100:102] = [srt.PCM16_CEILING, -srt.PCM16_CEILING]
        original[102] = -1.0  # PCM16's negative boundary is valid without gain changes.
        prepared = srt.fit_cue_audio(original, 48000, document.cues[0])
        with tempfile.TemporaryDirectory() as directory:
            for format in ["wav", "flac"]:
                with self.subTest(format=format):
                    previous = Path(directory) / f"original.{format}"
                    updated = Path(directory) / f"updated.{format}"
                    sf.write(previous, original, 48000, format=format.upper(), subtype="PCM_16")
                    srt.export_audio(updated, prepared.samples, format)
                    self.assertEqual(updated.read_bytes(), previous.read_bytes())

    def test_overload_uses_one_uniform_gain_instead_of_clipping_for_all_formats(self):
        original = tone(.5) * 15  # float peak 1.8, a possible stretched-waveform peak
        original[6000:12000] *= .25
        original_copy = original.copy()
        gain = np.float32(srt.PCM16_CEILING / float(np.max(abs(original))))
        expected = original * gain
        if np.max(abs(expected)) > srt.PCM16_CEILING:
            expected = original * np.nextafter(gain, np.float32(0))
        with tempfile.TemporaryDirectory() as directory:
            for format in ["wav", "flac"]:
                with self.subTest(format=format):
                    path = Path(directory) / f"protected.{format}"
                    srt.export_audio(path, original, format)
                    result, rate = sf.read(path, dtype="float32")
                    self.assertEqual(rate, 48000)
                    self.assertEqual(len(result), len(original))
                    self.assertLessEqual(float(np.max(abs(result))), srt.PCM16_CEILING)
                    np.testing.assert_allclose(result, expected, atol=1 / 32768)
                    self.assertGreater(float(np.max(abs(result[:6000]))), .9)
                    self.assertLess(float(np.max(abs(result[6000:12000]))), .251)
            # Inspect exactly the float PCM supplied to MP3. Lossy decoding can
            # have codec overshoot; this verifies the encoder receives no
            # clipped/flattened peaks and the same constant gain as WAV/FLAC.
            path = Path(directory) / "protected.mp3"
            with patch.object(srt.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)) as encoder:
                srt.export_audio(path, original, "mp3", ffmpeg=self.ffmpeg)
            encoded_input = np.frombuffer(encoder.call_args.kwargs["input"], dtype="<f4")
            assert_array_equal(encoded_input, expected)
            self.assertLessEqual(float(np.max(abs(encoded_input))), srt.PCM16_CEILING)
            # Also exercise the real MP3 encoder after the overloaded input.
            srt.export_audio(path, original, "mp3", ffmpeg=self.ffmpeg)
            self.assertEqual(sf.info(path).samplerate, 48000)
            self.assertAlmostEqual(sf.info(path).duration, .5, delta=.05)
        assert_array_equal(original, original_copy)

    def test_lossless_pcm16_and_mp3_exports_have_correct_timeline_and_rate(self):
        timeline = np.zeros(48000, dtype=np.float32)
        timeline[12000:36000] = tone(.5)
        with tempfile.TemporaryDirectory() as directory:
            for format in ["wav", "flac", "mp3"]:
                with self.subTest(format=format):
                    path = Path(directory) / f"result.{format}"
                    self.assertEqual(srt.export_audio(path, timeline, format, ffmpeg=self.ffmpeg), path)
                    info = sf.info(path)
                    self.assertEqual(info.samplerate, 48000)
                    self.assertEqual(info.channels, 1)
                    self.assertAlmostEqual(info.duration, 1, delta=.05)
                    if format != "mp3":
                        self.assertEqual(info.subtype, "PCM_16")
                        output, rate = sf.read(path, dtype="float32")
                        self.assertEqual(rate, 48000)
                        np.testing.assert_array_equal(output[:12000], 0)
                        np.testing.assert_allclose(output, timeline, atol=1 / 32768)
            for invalid in [np.zeros(48000), np.full(10, np.nan)]:
                with self.assertRaises(srt.SrtError):
                    srt.export_audio(Path(directory) / "bad.wav", invalid, "wav")
            self.assertFalse((Path(directory) / "bad.wav").exists())


if __name__ == "__main__":
    unittest.main()
