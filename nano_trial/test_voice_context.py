"""CPU contracts for idle reconfiguration and bounded reference features."""
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from nano_trial.voice_context import VoiceContext, concurrency_value


class VoiceContextTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.folder = Path(self.temporary.name)
        self.reference = self.folder / "reference.wav"
        self.reference.write_bytes(b"first reference")
        self.encoder = AsyncMock(side_effect=lambda audio, kind: b"latents:" + audio)
        self.voice = VoiceContext(self.encoder, 4, cache_size=2)

    async def test_model_ready_without_voice_then_configures_full_inputs(self):
        await self.voice.configure({"reference": None, "concurrency": 2})
        self.encoder.assert_not_called()
        with self.assertRaisesRegex(ValueError, "chọn giọng"):
            self.voice.require_voice()
        await self.voice.configure({"reference": str(self.reference), "transcript": "Full prompt",
                                    "use_prompt_text": True, "cfg": 2.5, "seed": 0, "concurrency": 4})
        self.voice.require_voice()
        self.assertEqual(self.voice.config["transcript"], "Full prompt")
        self.assertEqual(self.voice.config["cfg"], 2.5)
        self.assertEqual(self.voice.config["seed"], 0)
        self.assertEqual(self.voice.config["concurrency"], 4)
        self.assertEqual(self.voice.latents, b"latents:first reference")

    async def test_settings_and_voice_switch_reuse_features_but_changed_file_does_not(self):
        await self.voice.configure({"reference": str(self.reference)})
        original = self.voice.latents
        await self.voice.configure({"seed": 1234, "cfg": 1.5, "concurrency": 3})
        self.assertIs(self.voice.latents, original)
        self.encoder.assert_awaited_once()
        second = self.folder / "second.wav"
        second.write_bytes(b"second")
        await self.voice.configure({"reference": str(second)})
        await self.voice.configure({"reference": str(self.reference)})
        self.assertEqual(self.encoder.await_count, 2)
        self.reference.write_bytes(b"changed reference longer")
        await self.voice.configure({"reference": str(self.reference)})
        self.assertEqual(self.encoder.await_count, 3)
        self.assertEqual(self.voice.latents, b"latents:changed reference longer")

    async def test_cache_is_lru_bounded_and_clearing_current_voice_does_not_encode(self):
        paths = []
        for index in range(3):
            path = self.folder / f"ref-{index}.wav"
            path.write_bytes(bytes([index]))
            paths.append(path)
            await self.voice.configure({"reference": str(path)})
        self.assertEqual(len(self.voice._cache), 2)
        await self.voice.configure({"reference": str(paths[0])})
        self.assertEqual(self.encoder.await_count, 4)
        await self.voice.configure({"reference": None})
        self.assertIsNone(self.voice.latents)
        self.assertEqual(len(self.voice._cache), 2)

    async def test_invalid_configuration_never_mutates_ready_voice(self):
        await self.voice.configure({"reference": str(self.reference)})
        original, latents = self.voice.config, self.voice.latents
        for values in ({"concurrency": 1}, {"concurrency": True}, {"seed": -1}, {"seed": 2 ** 32},
                       {"cfg": float("nan")}, {"cfg": 4}, {"use_prompt_text": 1}, {"transcript": None}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                await self.voice.configure(values)
            self.assertIs(self.voice.config, original)
            self.assertIs(self.voice.latents, latents)
        small = VoiceContext(self.encoder, 2)
        with self.assertRaisesRegex(ValueError, "vượt"):
            await small.configure({"concurrency": 4})

    async def test_reference_mutating_during_encoding_is_not_cached(self):
        async def changing_reference(audio, kind):
            self.reference.write_bytes(b"replacement reference")
            return b"stale features"
        voice = VoiceContext(changing_reference, 4)
        with self.assertRaisesRegex(ValueError, "thay đổi"):
            await voice.configure({"reference": str(self.reference)})
        self.assertEqual(len(voice._cache), 0)
        self.assertIsNone(voice.latents)

    def test_invalid_capacity_is_rejected(self):
        for value in (1, 5, "4", 4.0, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                concurrency_value(value)


class WorkerProtocolTests(unittest.IsolatedAsyncioTestCase):
    async def test_preload_reconfigure_and_multiple_commands_keep_one_model(self):
        import numpy as np
        import soundfile as sf
        import threading
        from nano_trial import pipeline, voice_context

        path = Path(__file__).with_name("srt_worker.py")
        spec = importlib.util.spec_from_file_location("_nano_worker_cpu_test", path)
        worker = importlib.util.module_from_spec(spec)
        server = SimpleNamespace(wait_for_ready=AsyncMock(),
                                 get_model_info=AsyncMock(return_value={"sample_rate": 48000}),
                                 encode_latents=AsyncMock(side_effect=lambda data, kind: b"encoded:" + data),
                                 stop=AsyncMock())
        generated = []
        async def generate(**values):
            generated.append(values)
            yield np.ones(64, dtype=np.float32) * .1
        server.generate = generate
        model = SimpleNamespace(from_pretrained=Mock(return_value=server))
        modules = {"fast_load": SimpleNamespace(install_fast_load=lambda: None),
                   "runtime": SimpleNamespace(install_runtime=lambda: None),
                   "pipeline": pipeline, "voice_context": voice_context,
                   "nanovllm_voxcpm": SimpleNamespace(VoxCPM=model)}
        with tempfile.TemporaryDirectory() as temporary, patch.dict(sys.modules, modules):
            root = Path(temporary)
            reference = root / "reference.wav"
            reference.write_bytes(b"reference audio")
            config = {"model": "saved-model", "steps": 10, "concurrency": 2, "engine_capacity": 4,
                      "work_directory": str(root), "reference": None}
            commands = [config,
                        {"op": "configure", "reference": str(reference), "transcript": "Full sample",
                         "use_prompt_text": True, "cfg": 2, "seed": 123, "concurrency": 4},
                        {"op": "stream", "id": "first", "items": [["Sentence one."]]},
                        {"op": "ack", "id": "first", "index": 0},
                        {"id": "warmup", "items": [["Xin chào."]]},
                        {"op": "configure", "concurrency": 3, "seed": 0},
                        {"id": "second", "items": [["Sentence two."]]}]
            written_on = []
            real_write = sf.write

            def write_audio(*args, **kwargs):
                written_on.append(threading.current_thread().ident)
                return real_write(*args, **kwargs)

            with patch("sys.stdin", io.StringIO("\n".join(json.dumps(value) for value in commands) + "\n")), \
                    patch.object(sf, "write", side_effect=write_audio):
                spec.loader.exec_module(worker)
                events = []
                worker.emit = lambda **value: events.append(value)
                await worker.main()
            self.assertEqual(len(written_on), 3)
            self.assertTrue(all(ident != threading.current_thread().ident for ident in written_on))
            for filename in ("first-0.wav", "warmup-0.wav", "second-0.wav"):
                pcm, rate = sf.read(root / filename, dtype="int16")
                self.assertEqual(rate, 48000)
                np.testing.assert_array_equal(pcm, np.full(64, 32767, dtype=np.int16))
            model.from_pretrained.assert_called_once()
            self.assertEqual(model.from_pretrained.call_args.kwargs["max_num_seqs"], 4)
            self.assertEqual(model.from_pretrained.call_args.kwargs["inference_timesteps"], 10)
            server.encode_latents.assert_awaited_once()
            server.stop.assert_awaited_once()
            self.assertEqual([event["type"] for event in events],
                             ["ready", "configured", "cue", "done", "audio", "configured", "audio"])
            self.assertEqual(events[1], {"type": "configured"})
            self.assertEqual([row["seed"] for row in generated], [123, 123, 0])
            self.assertTrue(all(row["prompt_text"] == "Full sample" for row in generated))
            self.assertTrue(all(row["ref_audio_latents"] == b"encoded:reference audio" for row in generated))
            self.assertTrue(all(row["max_generate_length"] == 512 for row in generated))

    async def test_worker_rejects_oversized_batches_without_generating(self):
        from nano_trial import pipeline, voice_context

        server = SimpleNamespace(wait_for_ready=AsyncMock(),
                                 get_model_info=AsyncMock(return_value={"sample_rate": 48000}),
                                 encode_latents=AsyncMock(return_value=b"latents"),
                                 generate=Mock(side_effect=AssertionError("Oversized batch must not generate")),
                                 stop=AsyncMock())
        model = SimpleNamespace(from_pretrained=Mock(return_value=server))
        modules = {"fast_load": SimpleNamespace(install_fast_load=lambda: None),
                   "runtime": SimpleNamespace(install_runtime=lambda: None),
                   "pipeline": pipeline, "voice_context": voice_context,
                   "nanovllm_voxcpm": SimpleNamespace(VoxCPM=model)}
        spec = importlib.util.spec_from_file_location("_nano_worker_oversized_batch", Path(__file__).with_name("srt_worker.py"))
        worker = importlib.util.module_from_spec(spec)
        with tempfile.TemporaryDirectory() as temporary, patch.dict(sys.modules, modules):
            root = Path(temporary)
            reference = root / "reference.wav"
            reference.write_bytes(b"reference")
            config = {"model": "saved-model", "steps": 10, "concurrency": 2, "engine_capacity": 4,
                      "work_directory": str(root), "reference": str(reference), "seed": 123}
            command = {"id": "too-many", "items": [["one"], ["two"], ["three"]]}
            source = "\n".join(json.dumps(value) for value in (config, command)) + "\n"
            with patch("sys.stdin", io.StringIO(source)):
                spec.loader.exec_module(worker)
                worker.emit = lambda **value: None
                with self.assertRaises(ValueError):
                    await worker.main()
            server.generate.assert_not_called()
            server.stop.assert_awaited_once()
            model.from_pretrained.assert_called_once()


if __name__ == "__main__":
    unittest.main()
