import io
import json
import tempfile
import threading
import time
import unittest
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from voice_studio import app as studio


SOURCE = ("8\n00:00:00.250 --> 00:00:01,250\n<b>Xin chào.</b>\n\n"
          "2\n00:00:02,000 --> 00:00:03,000\n{\\an8}Xin chào.\n")


class SrtApiTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="srt-api-", dir=studio.ROOT / ".runtime")
        self.store = studio.VoiceStore(Path(self.directory.name))
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.voice_id = "a" * 32
        directory = self.store.voices / self.voice_id
        directory.mkdir()
        self.wave = (.12 * np.sin(2 * np.pi * 220 * np.arange(72000) / 48000)).astype(np.float32)
        self.fixture = directory / "reference.wav"
        sf.write(self.fixture, self.wave, 48000)
        self.store.write_json(directory / "voice.json", {
            "id": self.voice_id, "name": "Giọng API", "description": "", "origin": "created",
            "transcript": "Lời mẫu", "seed": 42, "created_at": "2026-10-21T00:00:00Z",
            "duration": 1.5, "audio_url": f"/api/voices/{self.voice_id}/audio",
        })
        self.synth = Mock(return_value=(self.wave, 48000))
        nano = Mock()
        nano.iter_synthesize.side_effect = lambda texts, voice, settings: (self.synth(text, voice, settings) for text in texts)
        self.nano_runtime = Mock()
        self.nano_factory = self.nano_runtime.session
        self.nano_factory.side_effect = lambda *args, **kwargs: nullcontext(nano)
        self.nano_runtime.snapshot.return_value = {"state": "ready", "message": "Nano sẵn sàng.",
                                                   "voice_id": self.voice_id, "read_mode": "faithful", "nano_concurrency": 4}
        self.patches = [patch.object(studio, "store", self.store), patch.object(studio, "executor", self.executor),
                        patch.object(studio, "_srt_service", None),
                        patch.object(studio, "nano_available", return_value=True),
                        patch.object(studio, "get_nano_runtime", return_value=self.nano_runtime)]
        for item in self.patches:
            item.start()
        self.client = TestClient(studio.app)

    def tearDown(self):
        service = studio.current_srt_service()
        if service and service.active_run_id:
            service.cancel_run(service.active_run_id)
        self.executor.shutdown(wait=True, cancel_futures=True)
        self.client.close()
        for item in reversed(self.patches):
            item.stop()
        self.directory.cleanup()

    def upload(self, name="phần thử.srt", source=SOURCE):
        response = self.client.post("/api/srt/files", files=[("files", (name, source.encode("utf-8"), "application/x-subrip"))])
        self.assertEqual(response.status_code, 201, response.text)
        self.assertEqual(response.json()["errors"], [])
        return response.json()["files"][0]

    def test_nano_missing_and_unknown_backend_are_rejected_before_queue_changes(self):
        row = self.upload()
        with patch.object(studio, "nano_available", return_value=False):
            response = self.client.post("/api/srt/runs", json={"voice_id": self.voice_id})
            self.assertEqual(response.status_code, 503)
        for backend in ("pytorch", "unknown"):
            response = self.client.post("/api/srt/runs", json={"voice_id": self.voice_id, "synthesis_backend": backend})
            self.assertEqual(response.status_code, 422)
        self.synth.assert_not_called()
        self.assertIsNone(studio.get_srt_service().active_run_id)
        self.assertEqual(self.client.get("/api/srt/files").json()["files"][0]["status"], row["status"])

    def test_saved_pytorch_settings_are_migrated_and_default_run_uses_nano(self):
        (self.store.root / "srt").mkdir()
        self.store.write_json(self.store.root / "srt/settings.json", {
            "synthesis_backend": "pytorch", "nano_concurrency": 4, "read_mode": "faithful", "rerun_completed": True,
        })
        config = self.client.get("/api/srt/config").json()
        self.assertNotIn("rerun_completed", config)
        self.assertEqual(config["synthesis_backend"], "nano")
        self.assertEqual([backend["value"] for backend in config["synthesis_backends"]], ["nano"])
        self.assertEqual(config["nano_concurrency"], 4)
        row = self.upload()
        run = self.wait(self.run_queue([row["id"]], nano_concurrency=4))
        self.assertEqual(run["status"], "completed", run)
        self.assertEqual(run["settings"]["synthesis_backend"], "nano")
        self.assertEqual(self.nano_factory.call_args.args[2]["synthesis_backend"], "nano")
        self.assertEqual(self.nano_factory.call_args.args[2]["nano_concurrency"], 4)
        self.assertEqual(self.nano_factory.call_args.args[3]["dit_steps"], 10)
        self.assertEqual(self.client.get("/api/srt/history").json()[0]["synthesis_backend"], "nano")

    def test_prepare_uses_shared_executor_and_cached_config_is_not_prepared_twice(self):
        from threading import Event
        with patch.object(studio, "_nano_prepare_future", None), patch.object(studio, "_nano_prepare_pending", None), \
                patch.object(studio, "_nano_prepare_completed_key", None), patch.object(studio, "_nano_stopping", Event()), \
                patch.object(studio, "current_nano_runtime", return_value=self.nano_runtime), patch.object(studio, "jobs", {}):
            payload = {"voice_id": self.voice_id, "read_mode": "balanced", "nano_concurrency": 4}
            response = self.client.post("/api/srt/prepare", json=payload)
            self.assertEqual(response.status_code, 202, response.text)
            future = studio._nano_prepare_future
            if future is not None:
                future.result(timeout=5)
            self.nano_runtime.preload.assert_called_once()
            self.assertEqual(self.nano_runtime.preload.call_args.args[2]["seed"], 42)
            self.assertEqual(self.nano_runtime.preload.call_args.args[2]["read_mode"], "faithful")
            self.assertEqual(self.nano_runtime.preload.call_args.args[3]["dit_steps"], 10)
            self.assertTrue(self.nano_runtime.preload.call_args.args[3]["use_prompt_text"])
            response = self.client.post("/api/srt/prepare", json=payload)
            self.assertEqual(response.status_code, 202, response.text)
            self.nano_runtime.preload.assert_called_once()
            self.assertEqual(self.client.get("/api/srt/config").json()["model_preparation"]["state"], "ready")

    def test_default_and_legacy_read_modes_always_run_with_full_ten_step_prompt(self):
        self.synth.return_value = (self.wave[:5760], 48000)
        for mode in (None, "fast", "balanced", "faithful"):
            with self.subTest(mode=mode):
                service = studio.get_srt_service()
                self.store.write_json(service.root / "settings.json", {"read_mode": mode or "fast"})
                self.assertEqual(self.client.get("/api/srt/config").json()["read_mode"], "faithful")
                row = self.upload()
                payload = {"voice_id": self.voice_id, "file_ids": [row["id"]], "reduce_pauses": False}
                if mode is not None:
                    payload["read_mode"] = mode
                response = self.client.post("/api/srt/runs", json=payload)
                self.assertEqual(response.status_code, 202, response.text)
                run = self.wait(response.json()["id"])
                self.assertEqual(run["status"], "completed", run)
                self.assertEqual(run["settings"]["read_mode"], "faithful")
                reference, voice, settings, profile = self.nano_factory.call_args.args
                self.assertEqual(reference, self.fixture)
                self.assertEqual(voice["transcript"], "Lời mẫu")
                self.assertEqual(settings["read_mode"], "faithful")
                self.assertEqual(profile, {"dit_steps": 10, "use_prompt_text": True})
                saved = json.loads((service.root / "settings.json").read_text(encoding="utf-8"))
                self.assertEqual(saved["read_mode"], "faithful")
        for endpoint in ("/api/srt/runs", "/api/srt/prepare"):
            response = self.client.post(endpoint, json={"voice_id": self.voice_id, "read_mode": "unknown"})
            self.assertEqual(response.status_code, 422, response.text)

    def test_switching_voice_prepares_its_seed_and_reference_before_the_run(self):
        voice_id = "b" * 32
        directory = self.store.voices / voice_id
        directory.mkdir()
        sf.write(directory / "reference.wav", self.wave, 48000)
        self.store.write_json(directory / "voice.json", {
            **self.store.get_voice(self.voice_id), "id": voice_id, "name": "Giọng khác", "seed": 0,
        })
        (self.store.root / "srt").mkdir(exist_ok=True)
        self.store.write_json(self.store.root / "srt/settings.json", {"voice_id": self.voice_id, "seed": 9876})
        row = self.upload()
        with patch.object(studio, "_nano_prepare_future", None), patch.object(studio, "_nano_prepare_pending", None), \
                patch.object(studio, "_nano_prepare_completed_key", None), patch.object(studio, "_nano_stopping", threading.Event()), \
                patch.object(studio, "current_nano_runtime", return_value=self.nano_runtime), patch.object(studio, "jobs", {}):
            response = self.client.post("/api/srt/prepare", json={"voice_id": voice_id, "read_mode": "faithful"})
            self.assertEqual(response.status_code, 202, response.text)
            future = studio._nano_prepare_future
            if future is not None:
                future.result(timeout=5)
            reference, voice, settings, mode = self.nano_runtime.preload.call_args.args
            self.assertEqual(reference, directory / "reference.wav")
            self.assertEqual((voice["id"], settings["seed"]), (voice_id, 0))
            run = self.wait(self.run_queue([row["id"]], voice_id=voice_id))
            self.assertEqual(run["status"], "completed", run)
            actual_reference, actual_voice, actual_settings, _ = self.nano_factory.call_args.args
            self.assertEqual(actual_reference, reference)
            self.assertEqual((actual_voice["id"], actual_settings["seed"]), (voice_id, settings["seed"]))

    def test_nano_concurrency_is_strict_and_saved_in_run_history_and_config(self):
        row = self.upload()
        for invalid in (1, 5, True, 2.5, "3"):
            response = self.client.post("/api/srt/runs", json={
                "voice_id": self.voice_id, "nano_concurrency": invalid,
            })
            self.assertEqual(response.status_code, 422, response.text)
        self.synth.assert_not_called()
        for concurrency in (3, 4):
            if concurrency == 4:
                row = self.upload()
            run_id = self.run_queue([row["id"]], nano_concurrency=concurrency)
            run = self.wait(run_id)
            self.assertEqual(run["status"], "completed", run)
            self.assertEqual(run["settings"]["nano_concurrency"], concurrency)
            result = next(item for item in self.client.get("/api/srt/history").json() if item["run_id"] == run_id)
            self.assertEqual(result["settings"]["nano_concurrency"], concurrency)
            self.assertEqual(self.client.get("/api/srt/config").json()["nano_concurrency"], concurrency)

    def run_queue(self, file_ids=None, **kwargs):
        response = self.client.post("/api/srt/runs", json={
            "voice_id": self.voice_id, "file_ids": file_ids, "speed": 1.15, "read_mode": "faithful", **kwargs,
            "tempo_method": kwargs.get("tempo_method", "speech"), "reduce_pauses": kwargs.get("reduce_pauses", False),
        })
        self.assertEqual(response.status_code, 202, response.text)
        return response.json()["id"]

    def wait(self, run_id):
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            response = self.client.get(f"/api/srt/runs/{run_id}")
            self.assertEqual(response.status_code, 200, response.text)
            run = response.json()
            if run["status"] not in {"queued", "running"}:
                return run
            time.sleep(.02)
        self.fail("SRT queue did not finish")

    def test_multi_upload_reports_bad_file_without_losing_valid_file(self):
        response = self.client.post("/api/srt/files", files=[
            ("files", ("hợp lệ.srt", SOURCE.encode("utf-8-sig"))), ("files", ("lỗi.srt", b"\xff\xfe")),
        ])
        self.assertEqual(response.status_code, 201)
        self.assertEqual(len(response.json()["files"]), 1)
        self.assertIn("UTF-8", response.json()["errors"][0]["message"])
        queued = self.client.get("/api/srt/files").json()
        self.assertEqual(len(queued["files"]), 1)
        self.assertIsNone(queued["active_run_id"])
        self.assertEqual(self.client.post("/api/srt/runs", json={"voice_id": self.voice_id, "speed": 2.1}).status_code, 422)

    def test_complete_pair_history_view_download_zip_and_configuration(self):
        row = self.upload()
        run_id = self.run_queue([row["id"]])
        run = self.wait(run_id)
        self.assertEqual(run["status"], "completed", run)
        self.assertEqual((run["current"], run["total"]), (2, 2))
        self.assertEqual(self.synth.call_count, 2)
        self.assertEqual([call.args[0] for call in self.synth.call_args_list], ["Xin chào.", "Xin chào."])
        result = self.client.get("/api/srt/history").json()[0]
        self.assertEqual(result["duration"], 3)
        self.assertEqual(result["audio_format"], "wav")
        self.assertEqual(result["tempo_engine"], "speech-wsola-r3")
        self.assertEqual(result["true_peak_ceiling_db"], -1.0)
        self.assertGreater(result["max_tempo"], 1)
        response = self.client.get(result["audio_url"])
        self.assertEqual(response.status_code, 200)
        audio, rate = sf.read(io.BytesIO(response.content))
        self.assertEqual(rate, 48000)
        self.assertEqual(len(audio), 144000)
        self.assertTrue(np.all(audio[:12000] == 0))
        self.assertTrue(np.all(audio[60000:96000] == 0))
        subtitle = self.client.get(result["srt_url"])
        self.assertEqual(subtitle.text.replace("\r\n", "\n"), SOURCE)
        self.assertNotIn("content-disposition", subtitle.headers)
        self.assertIn("attachment", self.client.get(result["srt_download_url"]).headers["content-disposition"])
        self.assertIn("attachment", self.client.get(result["download_url"]).headers["content-disposition"])
        bundle = self.client.get(result["bundle_url"])
        self.assertEqual(bundle.status_code, 200)
        with zipfile.ZipFile(io.BytesIO(bundle.content)) as archive:
            self.assertEqual({Path(name).suffix for name in archive.namelist()}, {".wav", ".srt"})
        self.assertFalse(list((studio.get_srt_service().root / "downloads").glob("*.zip")))
        with patch.object(studio.os, "startfile", create=True) as open_folder:
            self.assertEqual(self.client.post(f"/api/srt/results/{result['id']}/open-folder").status_code, 200)
            open_folder.assert_called_once_with(result["folder"])
        config = self.client.get("/api/srt/config").json()
        self.assertTrue(config["backend_ready"])
        self.assertTrue(config["speed_engine_ready"])
        self.assertEqual(config["speed_engine"], "speech-wsola-r3")
        self.assertEqual(config["speed"], 1.15)
        self.assertEqual(config["read_mode"], "faithful")
        self.assertEqual(self.client.get("/api/srt/files").json()["files"], [])
        self.assertEqual(run["files"][0]["status"], "completed")
        self.assertEqual(self.client.delete(f"/api/srt/files/{row['id']}").status_code, 404)
        self.assertEqual(len(self.client.get("/api/srt/history").json()), 1)
        self.assertEqual(self.client.get("/api/history").json(), [])

    def test_saved_offline_setting_and_legacy_request_use_the_only_safe_profile(self):
        (self.store.root / "srt").mkdir()
        self.store.write_json(self.store.root / "srt/settings.json", {
            "tempo_method": "r3", "tempo_engine": "rubberband-r3-offline",
        })
        config = self.client.get("/api/srt/config").json()
        self.assertEqual(config["tempo_method"], "speech")
        self.assertEqual(config["tempo_engine"], "speech-wsola-r3")
        self.assertEqual(config["speed_engine_label"], "Giữ giọng khi căn tốc độ")
        self.assertEqual([row["value"] for row in config["tempo_methods"]], ["speech"])
        row = self.upload()
        run = self.wait(self.run_queue([row["id"]], tempo_method="r3"))
        self.assertEqual(run["status"], "completed", run)
        self.assertEqual(run["settings"]["tempo_method"], "speech")
        result = self.client.get("/api/srt/history").json()[0]
        self.assertEqual(result["settings"]["tempo_method"], "speech")
        self.assertEqual(result["tempo_engine"], "speech-wsola-r3")

    def test_removed_quality_setting_cannot_trigger_retries_from_saved_or_legacy_clients(self):
        service = studio.get_srt_service()
        self.store.write_json(service.root / "settings.json", {"quality_retries": True})
        self.assertNotIn("quality_retries", self.client.get("/api/srt/config").json())
        row = self.upload()
        self.synth.return_value = (self.wave[:5760], 48000)
        run = self.wait(self.run_queue([row["id"]], speed=1.0, quality_retries=True))
        self.assertEqual(run["status"], "completed", run)
        self.assertEqual(self.synth.call_count, 2)
        self.assertNotIn("quality_retries", run["settings"])
        self.assertNotIn("quality_retries", self.nano_factory.call_args.args[2])
        result = self.client.get("/api/srt/history").json()[0]
        self.assertNotIn("quality_attempts", result)
        self.assertNotIn("quality", result["timings"])
        saved = json.loads((service.root / "settings.json").read_text(encoding="utf-8"))
        self.assertNotIn("quality_retries", saved)
        self.assertEqual(result["true_peak_ceiling_db"], -1.0)
        persisted = json.loads((self.store.root / "srt/settings.json").read_text("utf-8"))
        self.assertEqual(persisted["tempo_method"], "speech")

    def test_unknown_tempo_modes_are_rejected_without_changing_the_queue(self):
        row = self.upload()
        for method in ("wsola", "r2", ["speech"]):
            with self.subTest(method=method):
                response = self.client.post("/api/srt/runs", json={
                    "voice_id": self.voice_id, "file_ids": [row["id"]], "tempo_method": method,
                })
                self.assertEqual(response.status_code, 422, response.text)
        self.synth.assert_not_called()
        self.assertIsNone(studio.get_srt_service().active_run_id)
        self.assertEqual(self.client.get("/api/srt/files").json()["files"][0]["status"], "queued")

    def test_old_offline_result_metadata_remains_readable(self):
        row = self.upload()
        run = self.wait(self.run_queue([row["id"]]))
        self.assertEqual(run["status"], "completed", run)
        result = self.client.get("/api/srt/history").json()[0]
        metadata = studio.get_srt_service().results_directory / f"{result['id']}.json"
        legacy = json.loads(metadata.read_text("utf-8"))
        legacy["tempo_engine"] = "rubberband-r3-offline"
        legacy["settings"]["tempo_method"] = "r3"
        self.store.write_json(metadata, legacy)
        history = self.client.get("/api/srt/history").json()
        self.assertEqual(history[0]["tempo_engine"], "rubberband-r3-offline")
        self.assertEqual(history[0]["settings"]["tempo_method"], "r3")
        self.assertEqual(self.client.get(history[0]["audio_url"]).status_code, 200)
        self.assertEqual([item["value"] for item in self.client.get("/api/srt/config").json()["tempo_methods"]], ["speech"])

    def test_default_speech_profile_has_no_pause_reduction_setting(self):
        row = self.upload()
        response = self.client.post("/api/srt/runs", json={"voice_id": self.voice_id, "file_ids": [row["id"]]})
        self.assertEqual(response.status_code, 202, response.text)
        self.assertEqual(response.json()["settings"]["tempo_method"], "speech")
        self.assertNotIn("reduce_pauses", response.json()["settings"])
        run = self.wait(response.json()["id"])
        self.assertEqual(run["status"], "completed", run)
        result = self.client.get("/api/srt/history").json()[0]
        self.assertEqual(result["tempo_engine"], "speech-wsola-r3")
        self.assertEqual(result["true_peak_ceiling_db"], -1.0)
        self.assertEqual(sum(result["tempo_engines_used"].values()), 2)
        self.assertIn("silence_removed_ms", result)

    def test_removed_pause_setting_is_ignored_for_saved_settings_and_old_clients(self):
        service = studio.get_srt_service()
        self.store.write_json(service.root / "settings.json", {"reduce_pauses": True})
        self.assertNotIn("reduce_pauses", self.client.get("/api/srt/config").json())
        row = self.upload()
        run = self.wait(self.run_queue([row["id"]], reduce_pauses=True))
        self.assertEqual(run["status"], "completed", run)
        self.assertNotIn("reduce_pauses", run["settings"])
        self.assertNotIn("reduce_pauses", self.nano_factory.call_args.args[2])
        saved = json.loads((service.root / "settings.json").read_text(encoding="utf-8"))
        self.assertNotIn("reduce_pauses", saved)

    def test_missing_r3_is_reported_before_any_synthesis_and_wav_needs_no_ffmpeg(self):
        row = self.upload()
        with patch.object(studio, "find_rubberband", side_effect=studio.RubberBandUnavailable("missing")):
            response = self.client.post("/api/srt/runs", json={"voice_id": self.voice_id, "file_ids": [row["id"]]})
            self.assertEqual(response.status_code, 503)
            self.assertIn("install-rubberband.ps1", response.json()["detail"])
            self.synth.assert_not_called()
            self.assertFalse(self.client.get("/api/srt/config").json()["speed_engine_ready"])
        self.assertEqual(self.client.get("/api/srt/files").json()["files"][0]["status"], "queued")
        with patch.object(studio, "find_ffmpeg", side_effect=AssertionError("WAV does not need FFmpeg")):
            run = self.wait(self.run_queue([row["id"]], audio_format="wav"))
            self.assertEqual(run["status"], "completed", run)

    def test_missing_ffmpeg_only_blocks_mp3_and_speech_wav_remains_available(self):
        row = self.upload()
        with patch.object(studio, "find_ffmpeg", side_effect=ValueError("FFmpeg missing")):
            response = self.client.post("/api/srt/runs", json={"voice_id": self.voice_id, "file_ids": [row["id"]], "audio_format": "mp3"})
            self.assertEqual(response.status_code, 503)
            self.assertIn("FFmpeg", response.json()["detail"])
            self.synth.assert_not_called()
            methods = {m["value"]: m["available"] for m in self.client.get("/api/srt/config").json()["tempo_methods"]}
            self.assertTrue(methods["speech"])
            self.assertEqual(set(methods), {"speech"})
            run = self.wait(self.run_queue([row["id"]], tempo_method="speech", audio_format="wav"))
            self.assertEqual(run["status"], "completed", run)

    def test_active_srt_protects_voice_and_cancel_remains_retryable(self):
        row = self.upload()
        started, resume = threading.Event(), threading.Event()

        def synthesize(*args):
            started.set()
            if not resume.wait(5):
                raise RuntimeError("test release timeout")
            return self.wave, 48000

        self.synth.side_effect = synthesize
        run_id = self.run_queue([row["id"]])
        self.assertTrue(started.wait(5))
        try:
            self.assertEqual(self.client.get("/api/health").json()["active_jobs"], 1)
            self.assertEqual(self.client.delete(f"/api/voices/{self.voice_id}").status_code, 409)
            self.assertEqual(self.client.delete(f"/api/srt/files/{row['id']}").status_code, 409)
            self.assertEqual(self.client.post(f"/api/srt/runs/{run_id}/cancel").status_code, 200)
        finally:
            resume.set()
        run = self.wait(run_id)
        self.assertEqual(run["status"], "cancelled", run)
        self.assertEqual(self.client.get("/api/srt/files").json()["files"][0]["status"], "cancelled")
        self.assertEqual(self.client.get("/api/srt/history").json(), [])
        self.assertFalse(list((self.store.root / "srt" / "outputs").glob(".tmp-*")))
        self.assertEqual(self.client.get("/api/health").json()["active_jobs"], 0)


if __name__ == "__main__":
    unittest.main()
