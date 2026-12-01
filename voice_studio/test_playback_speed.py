import hashlib
import io
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from voice_studio.playback_speed import PCM16_CEILING, SpeedPreviewCache
from voice_studio.speech_speed import RubberBandUnavailable, SpeechSpeedError


class PlaybackSpeedTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.source = self.root / "original.wav"
        self.samples = (.2 * np.sin(2 * np.pi * 220 * np.arange(9600) / 48000)).astype(np.float32)
        sf.write(self.source, self.samples, 48000, subtype="FLOAT")
        self.calls = 0

        def stretch(audio, rate, speed):
            self.calls += 1
            return np.interp(np.linspace(0, len(audio) - 1, round(len(audio) / speed)),
                             np.arange(len(audio)), audio).astype(np.float32)

        self.stretch = stretch
        self.cache = SpeedPreviewCache(self.root / "cache", stretch=stretch)

    def tearDown(self):
        self.temporary.cleanup()

    @staticmethod
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def test_original_returned_at_one_and_cached_speed_never_changes_source(self):
        original_hash = self.digest(self.source)
        self.assertEqual(self.cache.get_preview(self.source, 1), self.source.resolve())
        self.assertEqual(self.calls, 0)
        preview = self.cache.get_preview(self.source, 1.25)
        self.assertEqual(self.cache.get_preview(self.source, 1.25), preview)
        self.assertEqual(self.calls, 1)
        self.assertEqual(self.digest(self.source), original_hash)
        self.assertEqual(sf.info(preview).frames, round(len(self.samples) / 1.25))
        self.assertEqual(sf.info(preview).samplerate, 48000)
        self.assertEqual(sf.info(preview).subtype, "PCM_16")
        self.assertFalse(list(self.cache.root.glob("*.tmp.wav")))
        restored = SpeedPreviewCache(self.cache.root, stretch=self.stretch)
        self.assertEqual(restored.get_preview(self.source, 1.25), preview)
        self.assertEqual(self.calls, 1)

    def test_changed_source_and_engine_version_invalidate_cache(self):
        first = self.cache.get_preview(self.source, 1.15)
        sf.write(self.source, self.samples / 2, 48000, subtype="FLOAT")
        second = self.cache.get_preview(self.source, 1.15)
        self.assertNotEqual(first, second)
        with patch("voice_studio.playback_speed.ENGINE_VERSION", "different-engine"):
            third = self.cache.get_preview(self.source, 1.15)
        self.assertNotEqual(second, third)
        self.assertEqual(self.calls, 3)

    def test_identical_concurrent_requests_share_one_operation(self):
        entered, release = threading.Event(), threading.Event()

        def stretch(*args):
            entered.set()
            self.assertTrue(release.wait(3))
            return self.stretch(*args)

        self.cache.stretch = stretch
        with ThreadPoolExecutor(max_workers=6) as pool:
            futures = [pool.submit(self.cache.get_preview, self.source, 1.15) for _ in range(6)]
            self.assertTrue(entered.wait(2))
            release.set()
            paths = [future.result(timeout=3) for future in futures]
        self.assertEqual(len(set(paths)), 1)
        self.assertEqual(self.calls, 1)
        self.assertEqual(self.cache.pending, {})

    def test_different_requests_use_at_most_two_cpu_operations(self):
        condition, release = threading.Condition(), threading.Event()
        active = maximum = entered = 0

        def stretch(*args):
            nonlocal active, maximum, entered
            with condition:
                active += 1
                entered += 1
                maximum = max(maximum, active)
                condition.notify_all()
            try:
                self.assertTrue(release.wait(3))
                return self.stretch(*args)
            finally:
                with condition:
                    active -= 1

        self.cache.stretch = stretch
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = [pool.submit(self.cache.get_preview, self.source, speed) for speed in (1.15, 1.25, 1.5)]
            with condition:
                self.assertTrue(condition.wait_for(lambda: entered == 2, timeout=2))
                self.assertEqual(maximum, 2)
            release.set()
            for future in futures:
                self.assertTrue(future.result(timeout=3).is_file())
        self.assertEqual(maximum, 2)
        self.assertEqual(self.calls, 3)

    def test_only_overloaded_preview_receives_uniform_gain(self):
        original_hash = self.digest(self.source)
        self.cache.stretch = lambda *args: self.samples
        low = self.cache.get_preview(self.source, 1.15)
        buffer = io.BytesIO()
        sf.write(buffer, self.samples, 48000, format="WAV", subtype="PCM_16")
        buffer.seek(0)
        expected, _ = sf.read(buffer, dtype="float32")
        actual, _ = sf.read(low, dtype="float32")
        np.testing.assert_array_equal(actual, expected)
        overload = self.samples * 6
        self.cache.stretch = lambda *args: overload
        high = self.cache.get_preview(self.source, 1.5)
        actual, _ = sf.read(high, dtype="float32")
        self.assertLessEqual(float(np.max(np.abs(actual))), PCM16_CEILING)
        self.assertEqual(int(np.count_nonzero(actual >= 1)), 0)
        np.testing.assert_allclose(actual, overload * (PCM16_CEILING / np.max(np.abs(overload))), atol=1 / 32768)
        self.assertEqual(self.digest(self.source), original_hash)

    def test_eviction_is_lru_bounded_and_keeps_foreign_sources(self):
        self.cache = SpeedPreviewCache(self.root / "cache", stretch=self.stretch, max_entries=2)
        foreign = self.cache.root / "source.wav"
        sf.write(foreign, self.samples, 48000)
        foreign_hash = self.digest(foreign)
        one = self.cache.get_preview(foreign, 1.15)
        two = self.cache.get_preview(foreign, 1.25)
        self.cache.get_preview(foreign, 1.15)
        three = self.cache.get_preview(foreign, 1.5)
        self.assertTrue(one.is_file())
        self.assertFalse(two.exists())
        self.assertTrue(three.is_file())
        self.assertEqual(self.digest(foreign), foreign_hash)
        self.assertEqual(len(self.cache.entries), 2)
        small = SpeedPreviewCache(self.root / "small", stretch=self.stretch, max_bytes=20000)
        old = small.get_preview(self.source, 1.15)
        newest = small.get_preview(self.source, 1.25)
        self.assertFalse(old.exists())
        self.assertTrue(newest.is_file())
        self.assertLessEqual(sum(path.stat().st_size for path in small.entries.values()), 20000)

    def test_failures_and_source_change_during_stretch_publish_nothing(self):
        def unavailable(*args):
            raise RubberBandUnavailable("Missing official R3")

        self.cache.stretch = unavailable
        with self.assertRaises(RubberBandUnavailable):
            self.cache.get_preview(self.source, 1.15)
        self.assertEqual(list(self.cache.root.iterdir()), [])
        self.assertEqual(self.cache.pending, {})

        def changed(audio, rate, speed):
            sf.write(self.source, self.samples[:5000], rate)
            return audio

        self.cache.stretch = changed
        with self.assertRaisesRegex(SpeechSpeedError, "vừa thay đổi"):
            self.cache.get_preview(self.source, 1.15)
        self.assertEqual(list(self.cache.root.iterdir()), [])
        self.cache.stretch = self.stretch
        write = sf.write

        def failed_write(path, *args, **kwargs):
            write(path, *args, **kwargs)
            raise OSError("Interrupted cache write")

        with patch("voice_studio.playback_speed.sf.write", side_effect=failed_write):
            with self.assertRaises(SpeechSpeedError):
                self.cache.get_preview(self.source, 1.15)
        self.assertEqual(list(self.cache.root.iterdir()), [])
        self.assertEqual(self.cache.pending, {})
        self.assertTrue(self.cache.get_preview(self.source, 1.15).is_file())

    def test_invalid_speed_and_memory_limit_fail_before_processing(self):
        for speed in (0, .4, 2.1, float("nan"), float("inf"), True, "1.25"):
            with self.assertRaises(SpeechSpeedError):
                self.cache.get_preview(self.source, speed)
        with patch("voice_studio.playback_speed.MAX_AUDIO_BYTES", 100):
            with self.assertRaisesRegex(SpeechSpeedError, "quá dài"):
                self.cache.get_preview(self.source, 1.15)
        self.assertEqual(self.calls, 0)
        self.assertEqual(list(self.cache.root.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
