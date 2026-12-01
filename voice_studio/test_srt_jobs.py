import json
import tempfile
import threading
import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
from fastapi import HTTPException

from voice_studio.srt_audio import fit_cue_audio, place_cue
from voice_studio.srt_jobs import SrtService


SRT = ("2\n00:00:03,000 --> 00:00:04,000\n<i>Xin chào.</i>\n\n"
       "1\n00:00:01.000 --> 00:00:02.000\nXin chào.\n").encode("utf-8")


class ManualExecutor:
    def __init__(self):
        self.tasks = []

    def submit(self, function, *args):
        result = Future()
        self.tasks.append((function, args, result))
        return result

    def run_next(self):
        function, args, result = self.tasks.pop(0)
        try:
            result.set_result(function(*args))
        except BaseException as error:
            result.set_exception(error)
            raise


class SrtQueueTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.base = Path(self.temporary.name)
        self.executor = ManualExecutor()
        self.calls = []
        self.voice = {"id": "a" * 32, "name": "Giọng thử", "text": "Mẫu giọng độc lập."}
        self.samples = (.1 * np.sin(2 * np.pi * 220 * np.arange(5760) / 48000)).astype(np.float32)

        def synthesize(text, voice, settings):
            self.calls.append((text, voice.copy(), settings.copy()))
            return self.samples.copy(), 48000

        self.synthesize = synthesize
        self.service = SrtService(self.base / "data", self.executor, lambda _: self.voice,
                                  prepare_run=self.prepare, output_directory=self.base / "outputs")

    @contextmanager
    def prepare(self, voice, settings):
        def stream(texts, voice, settings):
            for text in texts:
                yield self.synthesize(text, voice, settings)
        yield stream

    def tearDown(self):
        self.temporary.cleanup()

    def settings(self, **overrides):
        return {"voice_id": self.voice["id"], "speed": 1, "audio_format": "wav",
                "read_mode": "faithful", **overrides}

    def complete(self, settings=None):
        run = self.service.create_run(settings or self.settings())
        self.executor.run_next()
        return self.service.get_run(run["id"])

    def test_legacy_mode_is_normalized_and_every_run_has_safe_export_headroom(self):
        from voice_studio.audio_peak import measure_true_peak

        self.samples = (1.1 * np.cos(2 * np.pi * 440 * np.arange(5760) / 48000)).astype(np.float32)
        for method in ("speech", "r3"):
            with self.subTest(method=method):
                row = self.service.add_file(f"legacy-{method}.srt", SRT)
                settings = self.settings(tempo_method=method, file_ids=[row["id"]])
                run = self.complete(settings)
                self.assertEqual(run["status"], "completed", run)
                self.assertEqual(settings["tempo_method"], method)
                self.assertEqual(run["settings"]["tempo_method"], "speech")
                self.assertEqual(self.calls[-1][2]["tempo_method"], "speech")
                result = next(row for row in self.service.history() if row["run_id"] == run["id"])
                self.assertEqual(result["tempo_engine"], "speech-wsola-r3")
                self.assertEqual(result["true_peak_ceiling_db"], -1.0)
                audio, rate = sf.read(result["audio_path"], dtype="float32")
                self.assertEqual((len(audio), rate), (192000, 48000))
                self.assertLessEqual(measure_true_peak(audio, rate), 10 ** (-1 / 20) + 1 / 32768)

    def test_default_and_legacy_read_profiles_are_normalized_before_synthesis(self):
        for mode in (None, "fast", "balanced", "faithful"):
            with self.subTest(mode=mode):
                self.service.add_file("profile.srt", SRT)
                settings = self.settings()
                if mode is None:
                    settings.pop("read_mode")
                else:
                    settings["read_mode"] = mode
                run = self.complete(settings)
                self.assertEqual(run["status"], "completed", run)
                self.assertEqual(run["settings"]["read_mode"], "faithful")
                self.assertEqual(self.calls[-1][2]["read_mode"], "faithful")
                self.assertEqual(settings.get("read_mode"), mode)

    def test_backend_keeps_cue_order_and_restores_before_finishing(self):
        source = ("1\n00:00:00,000 --> 00:00:01,000\nMột.\n\n"
                  "2\n00:00:01,000 --> 00:00:02,000\nHai.\n\n"
                  "3\n00:00:02,000 --> 00:00:03,000\nMột.\n").encode()
        self.service.add_file("batch.srt", source)
        groups, lifecycle = [], []

        def stream(texts, voice, settings):
            groups.append(texts)
            for _ in texts:
                yield self.samples.copy(), 48000

        @contextmanager
        def prepare(voice, settings):
            lifecycle.append("start")
            try:
                yield stream
            finally:
                self.assertEqual(self.service.get_run(settings["_run_id"])["status"], "running")
                lifecycle.append("restored")

        self.service.prepare_run = prepare
        run = self.complete(self.settings(synthesis_backend="nano"))
        self.assertEqual(run["status"], "completed", run)
        self.assertEqual(groups, [["Một.", "Hai.", "Một."]])
        self.assertEqual(lifecycle, ["start", "restored"])
        self.assertEqual(self.calls, [])
        result = self.service.history()[0]
        self.assertEqual(result["synthesis_backend"], "nano")
        self.assertEqual(result["cue_count"], 3)
        self.assertEqual(run["current"], 3)
        self.assertEqual(Path(result["srt_path"]).read_text("utf-8"), source.decode())

    def test_streamed_nano_cues_are_fitted_in_order_and_closed_before_export(self):
        self.service.add_file("stream.srt", SRT)
        observed, closed = [], []
        samples = self.samples

        def stream(texts, voice, settings):
            observed.extend(texts)
            try:
                for _ in texts:
                    yield samples.copy(), 48000
            finally:
                closed.append(True)

        @contextmanager
        def prepare(voice, settings):
            yield stream

        self.service.prepare_run = prepare
        run = self.complete(self.settings(synthesis_backend="nano"))
        self.assertEqual(run["status"], "completed", run)
        self.assertEqual(run["current"], 2)
        self.assertEqual(observed, ["Xin chào.", "Xin chào."])
        self.assertEqual(closed, [True])
        self.assertEqual(len(self.service.history()), 1)

    def test_streamed_nano_cancellation_closes_the_generator_without_partial_bundle(self):
        self.service.add_file("cancel-stream.srt", SRT)
        closed = []
        service, samples = self.service, self.samples

        def stream(texts, voice, settings):
            try:
                service.cancel_run(settings["_run_id"])
                yield samples.copy(), 48000
            finally:
                closed.append(True)

        @contextmanager
        def prepare(voice, settings):
            yield stream

        self.service.prepare_run = prepare
        run = self.complete(self.settings(synthesis_backend="nano"))
        self.assertEqual(run["status"], "cancelled", run)
        self.assertEqual(closed, [True])
        self.assertEqual(self.service.history(), [])

    def test_first_cue_progress_is_published_while_second_cue_is_generating(self):
        self.service.add_file("progress.srt", SRT)
        second_started, first_published = threading.Event(), threading.Event()
        original_synthesize, original_save = self.synthesize, self.service._save_run

        def delayed_first_fit(audio, rate, cue, *args, **kwargs):
            if cue.start_ms == 1000:
                self.assertTrue(second_started.wait(3), "CPU fitting must overlap the next GPU call")
            return fit_cue_audio(audio, rate, cue, *args, **kwargs)

        def save_progress(run):
            original_save(run)
            if run["current"] == 1:
                first_published.set()

        def synthesis(*args):
            audio = original_synthesize(*args)
            if len(self.calls) == 2:
                second_started.set()
                self.assertTrue(first_published.wait(3), "First cue must publish before the next GPU call returns")
                self.assertEqual(self.service.get_run(self.service.active_run_id)["current"], 1)
                self.assertEqual(self.service.list_files()[0]["current"], 1)
            return audio

        self.synthesize = synthesis
        with patch("voice_studio.srt_jobs.fit_cue_audio", side_effect=delayed_first_fit), \
                patch.object(self.service, "_save_run", side_effect=save_progress):
            run = self.complete()
        self.assertEqual(run["status"], "completed", run)
        self.assertEqual(run["current"], 2)
        self.assertTrue(first_published.is_set())

    def test_cpu_completions_publish_in_order_when_second_fit_finishes_first(self):
        source = "\n\n".join(
            f"{index + 1}\n00:00:0{index},000 --> 00:00:0{index + 1},000\nCue {index + 1}."
            for index in range(4)).encode()
        self.service.add_file("ordered.srt", source)
        second_done = threading.Event()
        placed, progress, placed_at_second_completion = [], [], []
        original_save = self.service._save_run

        def delayed_first_fit(audio, rate, cue, *args, **kwargs):
            if cue.start_ms == 0:
                self.assertTrue(second_done.wait(3), "Second CPU worker must run independently")
            return fit_cue_audio(audio, rate, cue, *args, **kwargs)

        class ObservedPool(ThreadPoolExecutor):
            def submit(pool, function, *args, **kwargs):
                future = super().submit(function, *args, **kwargs)
                if args[2].start_ms == 1000:
                    def completed(_future):
                        placed_at_second_completion.extend(placed)
                        second_done.set()
                    future.add_done_callback(completed)
                return future

        def record_place(timeline, prepared):
            placed.append(prepared.start_sample)
            return place_cue(timeline, prepared)

        def save_progress(run):
            original_save(run)
            if run["current"] and (not progress or progress[-1] != run["current"]):
                progress.append(run["current"])

        with patch("voice_studio.srt_jobs.ThreadPoolExecutor", ObservedPool), \
                patch("voice_studio.srt_jobs.fit_cue_audio", side_effect=delayed_first_fit), \
                patch("voice_studio.srt_jobs.place_cue", side_effect=record_place), \
                patch.object(self.service, "_save_run", side_effect=save_progress):
            run = self.complete()
        self.assertEqual(run["status"], "completed", run)
        self.assertEqual(placed_at_second_completion, [], "Later fits must wait to publish in cue order")
        self.assertEqual(placed, [0, 48000, 96000, 144000])
        self.assertEqual(progress, [1, 2, 3, 4])

    def test_cpu_completion_error_reaches_worker_without_publishing_a_bundle(self):
        self.service.add_file("fit-error.srt", SRT)
        with patch("voice_studio.srt_jobs.fit_cue_audio", side_effect=RuntimeError("Cannot fit audio")), \
                self.assertLogs("voice_studio.srt_jobs", level="ERROR"):
            run = self.complete()
        self.assertEqual(run["status"], "failed", run)
        self.assertIn("Cannot fit audio", self.service.list_files()[0]["error"])
        self.assertEqual(self.service.history(), [])
        self.assertFalse(list((self.base / "outputs").glob(".tmp*")))

    def test_completed_files_are_skipped_even_with_removed_legacy_option(self):
        self.service.add_file("same.srt", SRT)
        self.assertEqual(self.complete()["status"], "completed")
        original = self.service.history()[0]
        for settings in (self.settings(), self.settings(rerun_completed=True)):
            with self.subTest(settings=settings), self.assertRaises(HTTPException) as failure:
                self.service.create_run(settings)
            self.assertEqual(failure.exception.status_code, 400)
        self.assertEqual(len(self.service.history()), 1)
        self.service.add_file("same.srt", SRT)
        run = self.complete(self.settings(rerun_completed=True))
        self.assertEqual(run["status"], "completed")
        self.assertEqual(run["total_files"], 1)
        self.assertNotIn("rerun_completed", run["settings"])
        self.assertEqual(len(self.service.history()), 2)
        self.assertTrue(Path(original["audio_path"]).is_file())

    def test_stream_cancel_restores_and_publishes_no_partial_file(self):
        self.service.add_file("cancel.srt", SRT)
        restored = []

        def stream(texts, voice, settings):
            self.service.cancel_run(settings["_run_id"])
            self.service.check_cancelled(settings["_run_id"])

        @contextmanager
        def prepare(voice, settings):
            try:
                yield stream
            finally:
                restored.append(True)

        self.service.prepare_run = prepare
        run = self.complete(self.settings(synthesis_backend="nano"))
        self.assertEqual(run["status"], "cancelled")
        self.assertEqual(restored, [True])
        self.assertEqual(self.service.history(), [])

    def test_backend_initialization_error_keeps_files_retryable(self):
        self.service.add_file("memory.srt", SRT)

        @contextmanager
        def prepare(voice, settings):
            raise RuntimeError("Nano thiếu VRAM")
            yield

        self.service.prepare_run = prepare
        with self.assertLogs("voice_studio.srt_jobs", level="ERROR"):
            run = self.complete(self.settings(synthesis_backend="nano"))
        self.assertEqual(run["status"], "failed")
        self.assertIn("VRAM", run["message"])
        self.assertEqual(self.service.history(), [])
        self.assertIsNone(self.service.active_run_id)
        self.assertEqual(self.service.list_files()[0]["status"], "queued")

    def test_atomic_pair_preserves_timing_duplicates_original_text_and_existing_bundles(self):
        row = self.service.add_file("../phim.srt", SRT)
        self.assertEqual(row["filename"], "phim.srt")
        run = self.complete()
        self.assertEqual(run["status"], "completed")
        self.assertEqual([call[0] for call in self.calls], ["Xin chào.", "Xin chào."])
        self.assertEqual(run["current"], 2)
        result = self.service.history()[0]
        self.assertEqual(Path(result["folder"]).name, "phim")
        self.assertEqual(Path(result["audio_path"]).stem, Path(result["srt_path"]).stem)
        audio, rate = sf.read(result["audio_path"])
        self.assertEqual(rate, 48000)
        self.assertEqual(len(audio), 4 * rate)
        self.assertFalse(np.any(audio[:rate]))
        self.assertTrue(np.any(audio[rate:rate * 2]))
        self.assertFalse(np.any(audio[rate * 2:rate * 3]))
        reformatted = Path(result["srt_path"]).read_text(encoding="utf-8")
        self.assertTrue(reformatted.startswith("2\n00:00:03,000"))
        self.assertIn("<i>Xin chào.</i>", reformatted)
        self.assertEqual(sf.info(result["audio_path"]).subtype, "PCM_16")
        self.assertEqual(set(result["timings"]), {"total", "model", "tempo", "export", "setup"})
        self.assertTrue(any("tốc độ 1.000×" in line for line in run["logs"]))
        self.assertFalse(list((self.base / "outputs").glob(".tmp*")))
        self.service.add_file("phim.srt", SRT)
        second = self.complete()
        self.assertEqual(second["completed_files"], 1)
        self.assertEqual(len(self.calls), 4)  # Completed rows never run again.
        self.assertEqual({Path(item["folder"]).name for item in self.service.history()}, {"phim", "phim_2"})
        self.assertTrue(Path(result["audio_path"]).is_file())

    def test_configuration_and_voice_snapshot_and_selected_subset(self):
        first = self.service.add_file("one.srt", SRT)
        second = self.service.add_file("two.srt", SRT)
        settings = self.settings(file_ids=[second["id"]])
        run = self.service.create_run(settings)
        settings["speed"] = 2
        self.voice["name"] = "Đã đổi ngoài hàng đợi"
        self.assertEqual(self.service.active_voice_ids(), {self.voice["id"]})
        self.assertEqual(self.service.active_run_id, run["id"])
        self.executor.run_next()
        self.assertEqual(self.calls[0][1]["name"], "Giọng thử")
        self.assertEqual(self.calls[0][2]["speed"], 1)
        self.assertEqual(self.service.history()[0]["voice_name"], "Giọng thử")
        rows = {row["id"]: row for row in self.service.list_files()}
        self.assertEqual(rows[first["id"]]["status"], "queued")
        self.assertNotIn(second["id"], rows)
        self.assertEqual(self.service.get_run(run["id"])["files"][0]["status"], "completed")
        self.assertIsNone(self.service.active_run_id)
        self.assertEqual(self.service.active_voice_ids(), set())

    def test_queued_cancellation_and_remove_preserve_uploaded_original_and_history(self):
        row = self.service.add_file("sample.srt", SRT)
        original = self.service.inputs / f"{row['id']}.srt"
        run = self.service.create_run(self.settings())
        with self.assertRaises(HTTPException) as error:
            self.service.remove_file(row["id"])
        self.assertEqual(error.exception.status_code, 409)
        self.assertEqual(self.service.cancel_run(run["id"])["status"], "cancelled")
        self.executor.run_next()
        self.assertEqual(self.calls, [])
        self.assertEqual(self.service.list_files()[0]["status"], "queued")
        self.service.remove_file(row["id"])
        self.assertEqual(original.read_bytes(), SRT)
        self.assertEqual(self.service.list_files(), [])
        self.service.add_file("sample.srt", SRT)
        self.complete()
        self.assertEqual(self.service.list_files(), [])
        self.assertEqual(len(self.service.history()), 1)

    def test_active_cancel_keeps_completed_file_and_unstarted_files_queued(self):
        one_cue = b"1\n00:00:00,000 --> 00:00:01,000\nHello\n"
        for filename in ("one.srt", "two.srt", "three.srt"):
            self.service.add_file(filename, one_cue)
        original_synthesize = self.synthesize

        def cancel_second(*args):
            result = original_synthesize(*args)
            if len(self.calls) == 2:
                self.service.cancel_run(self.service.active_run_id)
            return result

        self.synthesize = cancel_second
        run = self.complete()
        self.assertEqual(run["status"], "cancelled")
        self.assertEqual([row["status"] for row in self.service.list_files()], ["cancelled", "queued"])
        self.assertEqual([row["status"] for row in run["files"]], ["completed", "cancelled", "queued"])
        self.assertEqual(len(self.service.history()), 1)
        self.assertFalse(list((self.base / "outputs").glob(".tmp*")))
        self.synthesize = original_synthesize
        self.assertEqual(self.complete()["completed_files"], 2)
        self.assertEqual(len(self.service.history()), 3)
        self.assertEqual(self.service.list_files(), [])
        self.assertEqual([row["status"] for row in self.service.get_run(run["id"])["files"]], ["completed", "cancelled", "queued"])

    def test_model_failure_can_retry_and_does_not_publish_partial_output(self):
        self.service.add_file("broken.srt", SRT)
        original = self.synthesize
        self.synthesize = lambda *args: (_ for _ in ()).throw(RuntimeError("Model unavailable"))
        with self.assertLogs("voice_studio.srt_jobs", level="ERROR"):
            run = self.complete()
        self.assertEqual(run["status"], "failed")
        self.assertEqual(self.service.list_files()[0]["status"], "failed")
        self.assertEqual(self.service.history(), [])
        self.assertEqual(list((self.base / "outputs").iterdir()), [])
        self.synthesize = original
        self.assertEqual(self.complete()["status"], "completed")

    def test_long_cue_callback_can_cancel_between_predictions_without_polluting_settings(self):
        self.service.add_file("long.srt", SRT)

        def synthesis(text, voice, settings):
            self.service.check_cancelled(settings["_run_id"])
            self.service.cancel_run(settings["_run_id"])
            self.service.check_cancelled(settings["_run_id"])
            self.fail("No subsequent chunk may run after cancellation")

        self.synthesize = synthesis
        run = self.complete()
        self.assertEqual(run["status"], "cancelled")
        self.assertEqual(run["files"][0]["status"], "cancelled")
        self.assertNotIn("_run_id", run["settings"])
        metadata = json.loads((self.service.runs_directory / f"{run['id']}.json").read_text(encoding="utf-8"))
        self.assertNotIn("_run_id", metadata["settings"])

        def backend_fails_after_cancel(text, voice, settings):
            self.service.cancel_run(settings["_run_id"])
            raise RuntimeError("Backend disconnected while stopping")

        self.synthesize = backend_fails_after_cancel
        run = self.complete()
        self.assertEqual(run["status"], "cancelled")
        self.assertEqual(run["files"][0]["status"], "cancelled")
        self.assertIsNone(run["files"][0]["error"])

    def test_cancel_or_failure_during_export_cleans_staging_pair(self):
        self.service.add_file("export.srt", SRT)

        def interrupted_export(path, *args, **kwargs):
            Path(path).write_bytes(b"unfinished audio")
            self.service.cancel_run(self.service.active_run_id)

        with patch("voice_studio.srt_jobs.export_audio", side_effect=interrupted_export):
            run = self.complete()
        self.assertEqual(run["status"], "cancelled")
        self.assertEqual(self.service.history(), [])
        self.assertEqual(list((self.base / "outputs").iterdir()), [])

        def failed_export(path, *args, **kwargs):
            Path(path).write_bytes(b"unfinished audio")
            raise RuntimeError("Encoder failed")

        with patch("voice_studio.srt_jobs.export_audio", side_effect=failed_export):
            with self.assertLogs("voice_studio.srt_jobs", level="ERROR"):
                run = self.complete()
        self.assertEqual(run["status"], "failed")
        self.assertEqual(list((self.base / "outputs").iterdir()), [])

    def test_index_failure_and_cancel_before_publish_do_not_orphan_bundles_or_touch_existing(self):
        self.service.add_file("indexed.srt", SRT)
        existing = self.base / "outputs" / "indexed"
        existing.mkdir(parents=True)
        marker = existing / "keep.txt"
        marker.write_text("Keep existing results", encoding="utf-8")
        original_write = self.service._write

        def failing_index(path, value):
            if path.parent == self.service.results_directory:
                raise OSError("Result index is not writable")
            return original_write(path, value)

        with patch.object(self.service, "_write", side_effect=failing_index):
            with self.assertLogs("voice_studio.srt_jobs", level="ERROR"):
                run = self.complete()
        self.assertEqual(run["status"], "failed")
        self.assertEqual(self.service.history(), [])
        self.assertEqual(list((self.base / "outputs").iterdir()), [existing])
        self.assertEqual(list(self.service.results_directory.iterdir()), [])
        self.assertEqual(marker.read_text(encoding="utf-8"), "Keep existing results")

        def cancelled_index(path, value):
            result = original_write(path, value)
            if path.parent == self.service.results_directory:
                # The provisional metadata is not visible in history before
                # its directory is atomically published.
                self.assertEqual(self.service.history(), [])
                self.service.cancel_run(self.service.active_run_id)
            return result

        with patch.object(self.service, "_write", side_effect=cancelled_index):
            run = self.complete()
        self.assertEqual(run["status"], "cancelled")
        self.assertEqual(self.service.history(), [])
        self.assertEqual(list(self.service.results_directory.iterdir()), [])
        self.assertEqual(list((self.base / "outputs").iterdir()), [existing])
        self.assertEqual(self.complete()["status"], "completed")
        self.assertEqual(Path(self.service.history()[0]["folder"]).name, "indexed_2")
        self.assertEqual(marker.read_text(encoding="utf-8"), "Keep existing results")

    def test_each_success_leaves_queue_before_next_file_finishes(self):
        source = b"1\n00:00:00,000 --> 00:00:01,000\nHello\n"
        first = self.service.add_file("first.srt", source)
        second = self.service.add_file("second.srt", source)
        original = self.synthesize

        def synthesize(*args):
            audio = original(*args)
            if len(self.calls) == 2:
                self.assertEqual([row["id"] for row in self.service.list_files()], [second["id"]])
                disk_queue = json.loads((self.service.root / "queue.json").read_text("utf-8"))
                self.assertEqual([row["id"] for row in disk_queue], [second["id"]])
                active = self.service.get_run(self.service.active_run_id)
                self.assertEqual(active["status"], "running")
                self.assertEqual(active["completed_files"], 1)
                self.assertEqual([row["status"] for row in active["files"]], ["completed", "running"])
                self.assertEqual(len(self.service.history()), 1)
            return audio

        self.synthesize = synthesize
        run = self.complete()
        self.assertEqual(run["status"], "completed")
        self.assertEqual(self.service.list_files(), [])
        self.assertEqual(json.loads((self.service.root / "queue.json").read_text("utf-8")), [])
        self.assertEqual([row["id"] for row in run["files"]], [first["id"], second["id"]])
        self.assertEqual([row["status"] for row in run["files"]], ["completed", "completed"])
        self.assertEqual(len(self.service.history()), 2)

    def test_legacy_completed_queue_is_archived_and_stays_empty_after_restart(self):
        self.service.add_file("legacy.srt", SRT)
        run = self.complete()
        legacy_run = dict(run)
        legacy_files = legacy_run.pop("files")
        self.service._write(self.service.root / "queue.json", legacy_files)
        self.service._write(self.service.runs_directory / f"{run['id']}.json", legacy_run)
        for _ in range(2):
            restored = SrtService(self.service.root, ManualExecutor(), lambda _: self.voice, prepare_run=self.prepare)
            self.assertEqual(restored.list_files(), [])
            self.assertEqual(restored.get_run(run["id"])["files"][0]["status"], "completed")
            result = restored.history()[0]
            self.assertTrue(Path(result["audio_path"]).is_file())
            self.assertTrue(Path(result["srt_path"]).is_file())
        self.assertEqual(json.loads((self.service.root / "queue.json").read_text("utf-8")), [])

    def test_restart_restores_queue_history_and_interrupts_active_rows(self):
        self.service.add_file("finished.srt", SRT)
        self.complete()
        self.service.add_file("interrupted.srt", SRT)
        run = self.service.create_run(self.settings())
        self.service.files[0]["status"] = "running"
        self.service.runs[run["id"]]["status"] = "running"
        self.service._save_queue()
        self.service._save_run(self.service.runs[run["id"]])
        restored = SrtService(self.service.root, ManualExecutor(), lambda _: self.voice, prepare_run=self.prepare)
        self.assertEqual([row["status"] for row in restored.list_files()], ["cancelled"])
        self.assertEqual(restored.get_run(run["id"])["status"], "cancelled")
        self.assertEqual(len(restored.history()), 1)
        self.assertIsNone(restored.active_run_id)

    def test_invalid_inputs_ids_and_result_tampering_are_rejected(self):
        for filename, data in (("not.wav", SRT), ("invalid.srt", b"no timestamps"), ("invalid.srt", b"\xff")):
            with self.assertRaises(HTTPException) as error:
                self.service.add_file(filename, data)
            self.assertEqual(error.exception.status_code, 400)
        self.service.add_file("good.srt", SRT)
        for options in ({"speed": 0}, {"speed": float("nan")}, {"audio_format": "exe"}, {"read_mode": "unknown"}, {"file_ids": "not-list"},
                        {"nano_concurrency": 1}, {"nano_concurrency": 5}, {"nano_concurrency": True}, {"nano_concurrency": "3"},
                        {"synthesis_backend": "pytorch"}, {"tempo_method": "wsola"}):
            with self.assertRaises(HTTPException):
                self.service.create_run(self.settings(**options))
        for action in (self.service.get_run, self.service.get_result, self.service.remove_file):
            with self.assertRaises(HTTPException) as error:
                action("../outside")
            self.assertEqual(error.exception.status_code, 404)
        self.complete()
        result = self.service.history()[0]
        metadata = self.service.results_directory / f"{result['id']}.json"
        external = self.base / "private.txt"
        external.write_text("private", encoding="utf-8")
        result["audio_path"] = str(external)
        metadata.write_text(json.dumps(result), encoding="utf-8")
        with self.assertRaises(HTTPException):
            self.service.get_result(result["id"])
        self.assertEqual(self.service.history(), [])
        self.assertEqual(external.read_text(encoding="utf-8"), "private")

    def test_shared_single_worker_keeps_model_serialized_and_tts_callback_unlocked(self):
        self.service.add_file("shared.srt", SRT)
        started, release, callback_unlocked = threading.Event(), threading.Event(), threading.Event()
        original = self.synthesize
        executor = ThreadPoolExecutor(max_workers=1)
        self.service.executor = executor

        def synthesis(*args):
            def inspect_service():
                self.service.list_files()
                callback_unlocked.set()
            thread = threading.Thread(target=inspect_service)
            thread.start()
            self.assertTrue(callback_unlocked.wait(2), "Callback must not hold the service lock")
            thread.join()
            started.set()
            self.assertTrue(release.wait(3))
            return original(*args)

        self.synthesize = synthesis
        try:
            run = self.service.create_run(self.settings())
            self.assertTrue(started.wait(2))
            normal_read = executor.submit(lambda: "normal TTS")
            self.assertFalse(normal_read.done())
            release.set()
            self.assertEqual(normal_read.result(timeout=5), "normal TTS")
            self.assertEqual(self.service.get_run(run["id"])["status"], "completed")
        finally:
            release.set()
            executor.shutdown(wait=True)


if __name__ == "__main__":
    unittest.main()
