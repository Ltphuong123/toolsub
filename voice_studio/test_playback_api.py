import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from voice_studio import app as studio
from voice_studio.speech_speed import find_rubberband


class PlaybackApiTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="listen-api-", dir=studio.ROOT / ".runtime")
        self.store = studio.VoiceStore(Path(self.directory.name))
        self.audio_id = "b" * 32
        voice = self.store.voices / self.audio_id
        voice.mkdir()
        self.source = voice / "reference.wav"
        waveform = (.3 * np.sin(2 * np.pi * 220 * np.arange(48000) / 48000)).astype(np.float32)
        sf.write(self.source, waveform, 48000)
        self.store.write_json(voice / "voice.json", {"id": self.audio_id})
        self.patches = [patch.object(studio, "store", self.store), patch.object(studio, "_playback_cache", None)]
        for item in self.patches:
            item.start()
        self.client = TestClient(studio.app)

    def tearDown(self):
        self.client.close()
        for item in reversed(self.patches):
            item.stop()
        self.directory.cleanup()

    def test_original_speed_uses_original_bytes_and_validates_sources(self):
        original = self.source.read_bytes()
        reply = self.client.get(f"/api/playback/voice/{self.audio_id}?speed=1")
        self.assertEqual(reply.status_code, 200)
        self.assertEqual(reply.content, original)
        self.assertEqual(self.client.get("/api/playback/voice/not-an-id?speed=1.25").status_code, 404)
        self.assertEqual(self.client.get(f"/api/playback/voice/{'c' * 32}?speed=1.25").status_code, 404)
        for speed in ["0", "2.1", "nan", "inf"]:
            self.assertEqual(self.client.get(f"/api/playback/voice/{self.audio_id}?speed={speed}").status_code, 422)
        self.assertEqual(self.client.get(f"/api/playback/arbitrary/{self.audio_id}?speed=1.25").status_code, 422)

    def test_source_routes_and_dependency_errors_do_not_modify_original(self):
        before = self.source.read_bytes()
        render = self.store.renders / f"{self.audio_id}.wav"
        render.write_bytes(before)
        self.store.write_json(render.with_suffix(".json"), {"id": self.audio_id})
        reference = self.store.references / f"{self.audio_id}.wav"
        reference.write_bytes(before)
        self.store.write_json(reference.with_suffix(".json"), {"id": self.audio_id})
        service = Mock()
        service.get_result.return_value = {"audio_path": str(self.source)}
        with patch.object(studio, "get_srt_service", return_value=service):
            for kind in ["srt", "render", "reference"]:
                reply = self.client.get(f"/api/playback/{kind}/{self.audio_id}?speed=1")
                self.assertEqual(reply.status_code, 200)
                self.assertEqual(reply.content, before)
        for error, status, message in [(studio.RubberBandUnavailable("missing"), 503, "install-rubberband.ps1"),
                                       (studio.SpeechSpeedError("invalid output"), 400, "invalid output")]:
            with patch.object(studio, "get_playback_cache", return_value=Mock(get_preview=Mock(side_effect=error))):
                reply = self.client.get(f"/api/playback/voice/{self.audio_id}?speed=1.25")
                self.assertEqual(reply.status_code, status)
                self.assertIn(message, reply.json()["detail"])
        self.assertEqual(self.source.read_bytes(), before)

    def test_real_high_quality_preview_keeps_pitch_source_and_cached_audio(self):
        try:
            find_rubberband()
        except studio.RubberBandUnavailable as error:
            self.skipTest(str(error))
        before = hashlib.sha256(self.source.read_bytes()).hexdigest()
        reply = self.client.get(f"/api/playback/voice/{self.audio_id}?speed=1.25")
        self.assertEqual(reply.status_code, 200, reply.text if reply.status_code != 200 else "")
        output, rate = sf.read(io.BytesIO(reply.content), dtype="float32")
        self.assertEqual((len(output), rate), (38400, 48000))
        spectrum = abs(np.fft.rfft(output * np.hanning(len(output))))
        peak = np.fft.rfftfreq(len(output), 1 / rate)[np.argmax(spectrum)]
        self.assertAlmostEqual(peak, 220, delta=5)
        self.assertEqual(hashlib.sha256(self.source.read_bytes()).hexdigest(), before)
        self.assertEqual(self.client.get(f"/api/playback/voice/{self.audio_id}?speed=1.25").content, reply.content)


if __name__ == "__main__":
    unittest.main()
