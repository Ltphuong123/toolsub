import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from voice_studio.nano_backend import NanoRuntime, NanoSrtSession


class NanoLifecycleTests(unittest.TestCase):
    def test_persistent_worker_loading_failure_never_restores_standard_backend(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            session = NanoSrtSession(root, None, {}, {"cfg_value": 2, "seed": 42},
                                     {"dit_steps": 10, "use_prompt_text": True}, lambda text: [text],
                                     lambda: None, lambda message: None,
                                     restore_backend=False, engine_capacity=4)
            process, actions = Mock(), []
            process.poll.return_value = None
            process.pid = 12345
            with patch("voice_studio.nano_backend.nano_available", return_value=True), \
                    patch.object(session, "_switch", side_effect=actions.append), \
                    patch.object(session, "_read_events"), \
                    patch.object(session, "_exchange", side_effect=RuntimeError("VRAM")) as exchange, \
                    patch("voice_studio.nano_backend.subprocess.Popen", return_value=process), \
                    patch("voice_studio.nano_backend.subprocess.run"):
                with self.assertRaisesRegex(RuntimeError, "VRAM"):
                    session.__enter__()
                self.assertEqual(actions, ["Stop"])
                self.assertIsNone(exchange.call_args.args[0]["reference"])
                self.assertEqual(exchange.call_args.args[0]["engine_capacity"], 4)
            self.assertFalse(session.work.exists())

    def test_idle_configure_validates_ack_and_keeps_model_steps(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            settings = {"cfg_value": 2, "seed": 42, "nano_concurrency": 2}
            mode = {"dit_steps": 10, "use_prompt_text": True}
            session = NanoSrtSession(root, None, {}, settings, mode, None, lambda: None,
                                     lambda message: None, restore_backend=False, engine_capacity=4)
            changed = {**settings, "seed": 43, "nano_concurrency": 4}
            check, progress = Mock(), Mock()
            with patch.object(session, "_exchange", return_value={"type": "configured"}) as exchange:
                session.configure(root / "new.wav", {"transcript": "Lời mới"}, changed, mode, check, progress)
                self.assertEqual(exchange.call_args.args[0], {
                    "op": "configure", "reference": str(root / "new.wav"), "transcript": "Lời mới",
                    "use_prompt_text": True, "cfg": 2, "seed": 43, "concurrency": 4,
                })
                self.assertEqual(session.concurrency, 4)
                self.assertIs(session.check, check)
                with self.assertRaisesRegex(ValueError, "số bước"):
                    session.configure(None, {}, changed, {**mode, "dit_steps": 6}, check, progress)
                self.assertEqual(exchange.call_count, 1)
            with patch.object(session, "_exchange", return_value={"type": "done"}):
                with self.assertRaisesRegex(RuntimeError, "cập nhật"):
                    session.configure(None, {}, settings, mode, check, progress)

    def test_concurrency_is_validated_and_sent_to_owned_worker(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            for concurrency in (2, 3, 4):
                with self.subTest(concurrency=concurrency):
                    session = NanoSrtSession(root, root / "reference.wav", {"transcript": "Mẫu"},
                                             {"cfg_value": 2, "seed": 42, "nano_concurrency": concurrency},
                                             {"dit_steps": 10, "use_prompt_text": True},
                                             lambda text: [text], lambda: None, lambda message: None)
                    process = Mock()
                    process.poll.return_value = 0
                    with patch("voice_studio.nano_backend.nano_available", return_value=True), \
                            patch.object(session, "_switch"), patch.object(session, "_read_events"), \
                            patch.object(session, "_exchange", return_value={"type": "ready"}) as exchange, \
                            patch("voice_studio.nano_backend.subprocess.Popen", return_value=process), \
                            patch("voice_studio.nano_backend.httpx.get", return_value=Mock(status_code=200)):
                        with session:
                            self.assertEqual(exchange.call_args.args[0]["concurrency"], concurrency)
                            self.assertEqual(exchange.call_args.args[0]["steps"], 10)
                    self.assertFalse(session.work.exists())
            for invalid in (0, 1, 5, True, 3.0, "3"):
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    NanoSrtSession(root, root / "ref.wav", {}, {"nano_concurrency": invalid},
                                   {}, None, lambda: None, lambda message: None)

    def test_loading_failure_terminates_owned_worker_and_restores_backend(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            session = NanoSrtSession(root, root / "reference.wav", {"transcript": "Mẫu"},
                                     {"cfg_value": 2, "seed": 42}, {"dit_steps": 10, "use_prompt_text": True},
                                     lambda text: [text], lambda: None, lambda message: None)
            process, actions = Mock(), []
            process.poll.return_value = None
            process.pid = 12345
            with patch("voice_studio.nano_backend.nano_available", return_value=True), \
                    patch.object(session, "_switch", side_effect=actions.append), \
                    patch.object(session, "_read_events"), \
                    patch.object(session, "_exchange", side_effect=RuntimeError("VRAM")), \
                    patch("voice_studio.nano_backend.subprocess.Popen", return_value=process), \
                    patch("voice_studio.nano_backend.subprocess.run") as terminate, \
                    patch("voice_studio.nano_backend.httpx.get", return_value=Mock(status_code=200)):
                with self.assertRaisesRegex(RuntimeError, "VRAM"):
                    session.__enter__()
                self.assertEqual(actions, ["Stop", "Start"])
                self.assertEqual(terminate.call_args.args[0], ["taskkill", "/PID", "12345", "/T", "/F"])
            self.assertFalse(session.work.exists())
            self.assertFalse(session.restore_required)

    def test_refused_backend_stop_never_launches_nano_or_kills_another_process(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            session = NanoSrtSession(root, root / "ref.wav", {}, {}, {}, None, lambda: None, lambda text: None)
            with patch("voice_studio.nano_backend.nano_available", return_value=True), \
                    patch.object(session, "_switch", side_effect=RuntimeError("Unexpected backend")) as switch, \
                    patch("voice_studio.nano_backend.subprocess.Popen") as launch:
                with self.assertRaisesRegex(RuntimeError, "Unexpected backend"):
                    session.__enter__()
                launch.assert_not_called()
                switch.assert_called_once_with("Stop")


class NanoStreamingProtocolTests(unittest.TestCase):
    command_id = "e" * 32

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.session = NanoSrtSession(
            self.root, self.root / "reference.wav", {"transcript": "Sample"},
            {"cfg_value": 2, "seed": 42}, {"dit_steps": 10, "use_prompt_text": True},
            lambda text: text.split("|"), lambda: None, lambda message: None,
        )
        self.session.runtime.mkdir()
        self.session.work = self.session.runtime / "srt-nano-test"
        self.session.work.mkdir()
        self.patch_uuid = patch("voice_studio.nano_backend.uuid.uuid4", return_value=Mock(hex=self.command_id))
        self.patch_uuid.start()
        self.addCleanup(self.patch_uuid.stop)

    def audio_file(self, index, *, parent=None):
        path = (parent or self.session.work) / f"cue-{index}.wav"
        sf.write(path, np.full(24, (index + 1) / 8, dtype=np.float32), 48000, subtype="PCM_16")
        return path

    def cue(self, index, path):
        return {"type": "cue", "id": self.command_id, "index": index, "path": str(path)}

    def done(self, count):
        return {"type": "done", "id": self.command_id, "count": count}

    def test_batch_warmup_reads_and_deletes_all_owned_cue_files(self):
        paths = [self.audio_file(index) for index in range(4)]
        with patch.object(self.session, "_exchange", return_value={
            "type": "audio", "paths": [str(path) for path in paths],
        }) as exchange:
            waves = self.session.synthesize_batch(["Xin chào."] * 4, {}, {})
        self.assertEqual(len(waves), 4)
        self.assertTrue(all(rate == 48000 for _, rate in waves))
        self.assertEqual(exchange.call_args.args[0]["items"], [["Xin chào."]] * 4)
        self.assertFalse(any(path.exists() for path in paths))
        self.assertEqual(list(self.session.work.glob("*.wav")), [])

    def test_ordered_audio_once_and_ack_only_after_consumer_advances(self):
        paths = [self.audio_file(0), self.audio_file(1)]
        events = [self.cue(index, path) for index, path in enumerate(paths)] + [self.done(2)]
        with patch.object(self.session, "_send") as send, \
                patch.object(self.session, "_receive", side_effect=events) as receive, \
                patch.object(self.session, "close") as close:
            stream = self.session.iter_synthesize(["first|part", "second"], {}, {})
            first, rate = next(stream)
            self.assertEqual(rate, 48000)
            np.testing.assert_array_equal(first, np.full(24, .125, dtype=np.float32))
            self.assertEqual(send.call_count, 1, "The first cue must not be acknowledged before consumption")
            self.assertEqual(send.call_args.args[0], {
                "op": "stream", "id": self.command_id, "items": [["first", "part"], ["second"]],
            })
            self.assertFalse(paths[0].exists())
            self.assertTrue(paths[1].exists())

            second, rate = next(stream)
            np.testing.assert_array_equal(second, np.full(24, .25, dtype=np.float32))
            self.assertEqual(rate, 48000)
            self.assertEqual(send.call_count, 2)
            self.assertEqual(send.call_args.args[0], {"op": "ack", "id": self.command_id, "index": 0})
            self.assertFalse(paths[1].exists())

            with self.assertRaises(StopIteration):
                next(stream)
            self.assertEqual(send.call_count, 3)
            self.assertEqual(send.call_args.args[0], {"op": "ack", "id": self.command_id, "index": 1})
            self.assertEqual(receive.call_count, 3)
            close.assert_not_called()

    def test_wrong_command_id_is_rejected_and_stream_is_force_closed(self):
        path = self.audio_file(0)
        event = {**self.cue(0, path), "id": "f" * 32}
        with patch.object(self.session, "_send") as send, \
                patch.object(self.session, "_receive", return_value=event), \
                patch.object(self.session, "close") as close:
            with self.assertRaises(RuntimeError):
                list(self.session.iter_synthesize(["first"], {}, {}))
            self.assertTrue(path.exists(), "A foreign event must not consume its audio")
            self.assertEqual(send.call_count, 1)
            close.assert_called_once_with(force=True)

    def test_duplicate_index_is_rejected_instead_of_publishing_audio_twice(self):
        first, second = self.audio_file(0), self.audio_file(1)
        events = [self.cue(0, first), self.cue(0, second)]
        with patch.object(self.session, "_send") as send, \
                patch.object(self.session, "_receive", side_effect=events), \
                patch.object(self.session, "close") as close:
            stream = self.session.iter_synthesize(["first", "second"], {}, {})
            next(stream)
            with self.assertRaises(RuntimeError):
                next(stream)
            self.assertTrue(second.exists())
            self.assertEqual(send.call_count, 2, "Only the valid first cue can be acknowledged")
            close.assert_called_once_with(force=True)

    def test_foreign_audio_path_is_rejected_and_left_untouched(self):
        foreign = self.audio_file(0, parent=self.root)
        with patch.object(self.session, "_send") as send, \
                patch.object(self.session, "_receive", return_value=self.cue(0, foreign)), \
                patch.object(self.session, "close") as close:
            with self.assertRaises(RuntimeError):
                list(self.session.iter_synthesize(["first"], {}, {}))
            self.assertTrue(foreign.exists())
            self.assertEqual(send.call_count, 1, "Invalid audio must never be acknowledged")
            close.assert_called_once_with(force=True)

    def test_wrong_done_count_force_closes_after_last_ack(self):
        for count in (0, 2):
            with self.subTest(count=count):
                path = self.audio_file(0)
                with patch.object(self.session, "_send") as send, \
                        patch.object(self.session, "_receive", side_effect=[self.cue(0, path), self.done(count)]), \
                        patch.object(self.session, "close") as close:
                    stream = self.session.iter_synthesize(["first"], {}, {})
                    next(stream)
                    with self.assertRaises(RuntimeError):
                        next(stream)
                    self.assertEqual(send.call_args.args[0], {"op": "ack", "id": self.command_id, "index": 0})
                    close.assert_called_once_with(force=True)

    def test_closing_midstream_restores_backend_without_acknowledging_unconsumed_work(self):
        path = self.audio_file(0)
        self.session.restore_required = True
        with patch.object(self.session, "_send") as send, \
                patch.object(self.session, "_receive", return_value=self.cue(0, path)) as receive, \
                patch.object(self.session, "close", wraps=self.session.close) as close, \
                patch.object(self.session, "_switch") as switch, \
                patch("voice_studio.nano_backend.httpx.get", return_value=Mock(status_code=200)):
            stream = self.session.iter_synthesize(["first", "second"], {}, {})
            next(stream)
            stream.close()
            close.assert_called_once_with(force=True)
            switch.assert_called_once_with("Start")
            self.assertTrue(self.session.closed)
            self.assertFalse(self.session.restore_required)
            self.assertFalse(self.session.work.exists())
            self.assertEqual(send.call_count, 1)
            self.assertEqual(receive.call_count, 1)

    def test_receive_timeout_force_closes_stream(self):
        with patch.object(self.session, "_send"), \
                patch.object(self.session, "_receive", side_effect=TimeoutError("stalled worker")), \
                patch.object(self.session, "close") as close:
            with self.assertRaisesRegex(TimeoutError, "stalled worker"):
                next(self.session.iter_synthesize(["first"], {}, {}))
            close.assert_called_once_with(force=True)


class FakeNanoSession:
    def __init__(self, root, reference, voice, settings, mode, split_text, check, progress,
                 *, restore_backend=True, engine_capacity=None):
        self.root, self.reference, self.voice = root, reference, voice
        self.settings, self.mode = dict(settings), dict(mode)
        self.check, self.progress = check, progress
        self.restore_backend, self.engine_capacity = restore_backend, engine_capacity
        self.restore_required = False
        self.closed = False
        self.process = Mock(pid=12345)
        self.process.poll.return_value = None
        self.entered = 0
        self.configure_calls, self.close_calls, self.switch_calls = [], [], []
        self.synthesize_batch = Mock(return_value=[])
        self.iter_synthesize = Mock(side_effect=AssertionError("Preload must not use an SRT stream"))

    def __enter__(self):
        self.entered += 1
        self.check()
        self.progress("Đang nạp Nano-vLLM và chuẩn bị kernel…")
        return self

    def configure(self, reference, voice, settings, mode, check, progress):
        self.configure_calls.append((reference, voice, settings, mode))
        self.reference, self.voice, self.settings, self.mode = reference, voice, dict(settings), dict(mode)
        self.check, self.progress = check, progress

    def close(self, force=False):
        self.close_calls.append(force)
        self.closed = True
        self.process.poll.return_value = 0

    def _switch(self, action):
        self.switch_calls.append(action)


class NanoRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.reference = self.root / "reference.wav"
        self.reference.write_bytes(b"reference")
        self.voice = {"id": "a" * 32, "transcript": "Lời mẫu"}
        self.settings = {"cfg_value": 2, "seed": 42, "nano_concurrency": 2, "read_mode": "faithful"}
        self.mode = {"dit_steps": 10, "use_prompt_text": True}
        self.instances = []

        def create(*args, **kwargs):
            instance = FakeNanoSession(*args, **kwargs)
            self.instances.append(instance)
            return instance

        factory_patch = patch("voice_studio.nano_backend.NanoSrtSession", side_effect=create)
        self.factory = factory_patch.start()
        self.addCleanup(factory_patch.stop)
        self.runtime = NanoRuntime(self.root, lambda text: [text])
        self.addCleanup(self.runtime.close)

    def preload(self, **changes):
        return self.runtime.preload(self.reference, self.voice, {**self.settings, **changes}, self.mode)

    def test_startup_and_repeated_runs_keep_one_worker_without_reload_or_reconfigure(self):
        snapshot = self.preload()
        self.assertEqual(snapshot["state"], "ready")
        self.assertEqual(snapshot["read_mode"], "faithful")
        self.assertEqual(snapshot["voice_id"], self.voice["id"])
        self.assertTrue(snapshot["has_reference"])
        worker = self.instances[0]
        self.assertEqual(worker.engine_capacity, 4)
        self.assertFalse(worker.restore_backend)
        for run_id in ("first", "second"):
            with self.runtime.session(self.reference, self.voice, {**self.settings, "_run_id": run_id}, self.mode) as current:
                self.assertIs(current, worker)
                self.assertEqual(self.runtime.snapshot()["state"], "busy")
            self.assertEqual(self.runtime.snapshot()["state"], "ready")
        self.assertEqual(len(self.instances), 1)
        self.assertEqual(worker.configure_calls, [])
        self.assertEqual(worker.close_calls, [])
        self.assertEqual(worker.synthesize_batch.call_count, 1)
        self.assertEqual(worker.synthesize_batch.call_args.args[0], ["Xin chào."] * 2)
        worker.iter_synthesize.assert_not_called()

    def test_preload_warms_selected_batch_once_before_ready_even_after_config_changes(self):
        original_create = self.factory.side_effect
        observed = []

        def create(*args, **kwargs):
            worker = original_create(*args, **kwargs)
            worker.synthesize_batch.side_effect = lambda *call: observed.append(self.runtime.snapshot()["state"])
            return worker

        self.factory.side_effect = create
        self.preload(nano_concurrency=4)
        worker = self.instances[0]
        self.assertEqual(observed, ["warming"])
        self.assertEqual(worker.synthesize_batch.call_args.args[0], ["Xin chào."] * 4)
        self.preload(nano_concurrency=4)
        self.runtime.preload(self.reference, {**self.voice, "transcript": "Lời khác"}, self.settings, self.mode)
        self.assertEqual(worker.synthesize_batch.call_count, 1)
        self.assertEqual(self.runtime.snapshot()["state"], "ready")
        self.runtime.preload(self.reference, self.voice, {**self.settings, "read_mode": "balanced"}, {**self.mode, "dit_steps": 6})
        self.assertEqual(len(self.instances), 2)
        self.assertEqual(self.instances[1].synthesize_batch.call_count, 1)
        self.assertEqual(observed, ["warming", "warming"])

    def test_no_voice_preload_warms_once_when_voice_becomes_available(self):
        self.runtime.preload(None, {}, self.settings, self.mode)
        worker = self.instances[0]
        worker.synthesize_batch.assert_not_called()
        self.preload()
        self.preload()
        self.assertEqual(len(self.instances), 1)
        self.assertEqual(worker.synthesize_batch.call_count, 1)

    def test_preload_after_real_lease_does_not_generate_an_extra_warmup(self):
        with self.runtime.session(self.reference, self.voice, self.settings, self.mode):
            pass
        self.preload()
        self.instances[0].synthesize_batch.assert_not_called()

    def test_failed_preload_warmup_closes_poisoned_worker_and_reports_error(self):
        original_create = self.factory.side_effect

        def create(*args, **kwargs):
            worker = original_create(*args, **kwargs)
            worker.synthesize_batch.side_effect = RuntimeError("warmup failed")
            return worker

        self.factory.side_effect = create
        with self.assertRaisesRegex(RuntimeError, "warmup failed"):
            self.preload()
        self.assertEqual(self.instances[0].close_calls, [True])
        self.assertEqual(self.runtime.snapshot()["state"], "error")
        self.assertIsNone(self.runtime.snapshot()["pid"])

    def test_voice_seed_and_concurrency_changes_reconfigure_without_model_reload(self):
        self.preload()
        worker = self.instances[0]
        changed = {**self.settings, "seed": 7, "nano_concurrency": 4}
        voice = {**self.voice, "id": "b" * 32, "transcript": "Lời khác"}
        with self.runtime.session(self.reference, voice, changed, self.mode) as current:
            self.assertIs(current, worker)
        self.reference.write_bytes(b"different reference audio")
        with self.runtime.session(self.reference, voice, changed, self.mode):
            pass
        self.assertEqual(len(self.instances), 1)
        self.assertEqual(len(worker.configure_calls), 2)
        self.assertEqual(self.runtime.snapshot()["nano_concurrency"], 4)
        self.assertEqual(self.runtime.snapshot()["voice_id"], voice["id"])

    def test_step_change_replaces_worker_but_never_starts_standard_backend(self):
        self.preload()
        previous = self.instances[0]
        mode = {**self.mode, "dit_steps": 6}
        with self.runtime.session(self.reference, self.voice, {**self.settings, "read_mode": "balanced"}, mode):
            pass
        self.assertEqual(len(self.instances), 2)
        self.assertEqual(previous.close_calls, [False])
        self.assertFalse(previous.restore_required)
        self.assertEqual(previous.switch_calls, [])
        self.assertEqual(self.runtime.snapshot()["steps"], 6)

    def test_replaced_reference_with_same_length_and_mtime_invalidates_voice_config(self):
        self.preload()
        previous = self.reference.stat()
        replacement = self.reference.with_name("replacement.wav")
        replacement.write_bytes(b"different")
        self.assertEqual(replacement.stat().st_size, previous.st_size)
        os.utime(replacement, ns=(previous.st_atime_ns, previous.st_mtime_ns))
        replacement.replace(self.reference)
        with self.runtime.session(self.reference, self.voice, self.settings, self.mode):
            pass
        self.assertEqual(len(self.instances), 1)
        self.assertEqual(len(self.instances[0].configure_calls), 1)

    def test_failed_lease_drops_worker_and_next_run_starts_fresh(self):
        self.preload()
        failed = self.instances[0]
        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            with self.runtime.session(self.reference, self.voice, self.settings, self.mode):
                raise RuntimeError("cancelled")
        self.assertEqual(failed.close_calls, [True])
        self.assertEqual(failed.switch_calls, [])
        self.assertEqual(self.runtime.snapshot()["state"], "error")
        self.assertIsNone(self.runtime.snapshot()["pid"])
        self.preload()
        self.assertEqual(len(self.instances), 2)
        self.assertEqual(self.runtime.snapshot()["state"], "ready")

    def test_cancelled_before_acquire_preserves_healthy_cached_worker(self):
        self.preload()
        worker = self.instances[0]

        def cancelled():
            raise RuntimeError("already cancelled")

        with self.assertRaisesRegex(RuntimeError, "already cancelled"):
            with self.runtime.session(self.reference, self.voice, self.settings, self.mode, check=cancelled):
                self.fail("Cancelled run must not be yielded")
        self.assertEqual(worker.close_calls, [])
        self.assertEqual(worker.configure_calls, [])
        self.assertEqual(self.runtime.snapshot()["state"], "ready")

    def test_dead_idle_worker_snapshot_stops_reporting_ready_without_cleanup_on_read(self):
        self.preload()
        previous = self.instances[0]
        previous.process.poll.return_value = 1
        snapshot = self.runtime.snapshot()
        self.assertEqual(snapshot["state"], "idle")
        self.assertIsNone(snapshot["pid"])
        self.assertFalse(snapshot["has_reference"])
        self.assertEqual(previous.close_calls, [], "API reads must not block on worker cleanup")
        self.preload()
        self.assertEqual(previous.close_calls, [True])
        self.assertEqual(len(self.instances), 2)
        self.assertEqual(self.runtime.snapshot()["state"], "ready")

    def test_idle_worker_does_not_retain_previous_run_cancellation_callback(self):
        cancelled = threading.Event()

        def check():
            if cancelled.is_set():
                raise RuntimeError("old run cancelled")

        with self.runtime.session(self.reference, self.voice, self.settings, self.mode, check=check):
            pass
        cancelled.set()
        self.instances[0].check()
        with self.runtime.session(self.reference, self.voice, self.settings, self.mode):
            pass
        self.assertEqual(len(self.instances), 1)

    def test_status_is_immediate_during_active_lease_and_shutdown_waits_for_it(self):
        entered, finish, closed = threading.Event(), threading.Event(), threading.Event()

        def use():
            with self.runtime.session(self.reference, self.voice, self.settings, self.mode):
                entered.set()
                finish.wait(3)

        reader = threading.Thread(target=use)
        reader.start()
        self.assertTrue(entered.wait(2))
        self.assertEqual(self.runtime.snapshot()["state"], "busy")
        closer = threading.Thread(target=lambda: (self.runtime.close(), closed.set()))
        closer.start()
        self.assertFalse(closed.wait(.05))
        finish.set()
        reader.join(2)
        closer.join(2)
        self.assertTrue(closed.is_set())
        self.assertEqual(self.instances[0].close_calls, [True])

    def test_shutdown_interrupts_loading_instead_of_waiting_for_load_timeout(self):
        entered, errors = threading.Event(), []

        def loading(worker):
            entered.set()
            while True:
                worker.check()
                threading.Event().wait(.01)

        def preload():
            try:
                self.preload()
            except RuntimeError as error:
                errors.append(str(error))

        with patch.object(FakeNanoSession, "__enter__", loading):
            loader = threading.Thread(target=preload)
            loader.start()
            self.assertTrue(entered.wait(2))
            self.runtime.close()
            loader.join(2)
        self.assertFalse(loader.is_alive())
        self.assertEqual(len(errors), 1)
        self.assertIn("đang đóng", errors[0])
        self.assertEqual(self.instances[0].close_calls, [True])
        self.assertEqual(self.runtime.snapshot()["state"], "idle")

    def test_preload_without_saved_voice_and_shutdown_never_restores_standard(self):
        snapshot = self.runtime.preload(None, {}, self.settings, self.mode)
        self.assertEqual(snapshot["state"], "ready")
        self.assertFalse(snapshot["has_reference"])
        worker = self.instances[0]
        self.assertIsNone(worker.reference)
        self.runtime.close()
        self.assertEqual(worker.close_calls, [True])
        self.assertEqual(worker.switch_calls, [])
        self.runtime.close()
        self.assertEqual(worker.close_calls, [True])

    def test_standard_reading_releases_nano_once_and_next_srt_reloads(self):
        self.preload()
        worker = self.instances[0]
        with patch("voice_studio.nano_backend.httpx.get", return_value=Mock(status_code=200)):
            self.runtime.release_for_standard()
            self.runtime.release_for_standard()
        self.assertEqual(worker.close_calls, [False])
        self.assertEqual(len(self.instances), 2)
        self.assertEqual(self.instances[1].switch_calls, ["Start"])
        self.assertEqual(self.runtime.snapshot()["state"], "released")
        self.preload()
        self.assertEqual(len(self.instances), 3)
        self.assertEqual(self.runtime.snapshot()["state"], "ready")

    def test_standard_backend_that_dies_is_restarted_for_the_next_read(self):
        with patch("voice_studio.nano_backend.httpx.get", side_effect=[
            Mock(status_code=200), Mock(status_code=503), Mock(status_code=200),
        ]):
            self.runtime.release_for_standard()
            self.runtime.release_for_standard()
        self.assertEqual(len(self.instances), 2)
        self.assertEqual([instance.switch_calls for instance in self.instances], [["Start"], ["Start"]])
