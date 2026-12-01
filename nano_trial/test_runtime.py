"""CPU contracts for graph eligibility, fresh inputs and safe eager fallback."""
from contextlib import nullcontext
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from nano_trial.runtime import _CFMGraphs, _patch_runner, install_runtime


class Tensor:
    def __init__(self, batch=1, *, cuda=True, dimensions=2):
        self.shape = (batch, 4) if dimensions == 2 else (batch, 4, 4)
        self.ndim = dimensions
        self.is_cuda = cuda
        self.device = "cuda:0" if cuda else "cpu"
        self.dtype = "bf16"
        self.source = None
        self.value = None

    def copy_(self, source):
        self.source = source

    def fill_(self, value):
        self.value = value
        return self

    def clone(self):
        return Tensor(self.shape[0], cuda=self.is_cuda, dimensions=self.ndim)


def inputs(batch=1, *, cuda=True):
    return {name: Tensor(batch, cuda=cuda) for name in ("mu", "cond", "temperature", "cfg_value", "z_noise")}


class RuntimeTests(unittest.TestCase):
    def test_unsupported_inputs_keep_original_forward_and_noise(self):
        calls = []
        original = lambda **values: calls.append(values) or "eager"
        graphs = _CFMGraphs(original, None)
        for values in (inputs(cuda=False), inputs(batch=3), {**inputs(), "z_noise": None}):
            self.assertEqual(graphs(**values), "eager")
            self.assertIs(calls[-1]["z_noise"], values["z_noise"])
        self.assertFalse(graphs._graphs)

    def test_replay_copies_noise_cfg_temperature_on_every_call(self):
        for batch in (1, 2, 3, 4):
            with self.subTest(batch=batch):
                values = inputs(batch)
                graphs = _CFMGraphs(lambda **_: self.fail("unexpected eager call"), None, batch)
                buffers = inputs(batch)
                replayed = []
                graph = SimpleNamespace(replay=lambda: replayed.append(True))
                graphs._graphs[batch] = (graphs._signature(values), buffers, graph, "audio")
                for current in (values, inputs(batch)):
                    self.assertEqual(graphs(**current), "audio")
                    for name in current:
                        self.assertIs(buffers[name].source, current[name])
                self.assertEqual(len(replayed), 2)

    def test_batch_above_configured_or_supported_cap_stays_eager(self):
        for configured, unsupported in ((1, 2), (2, 3), (3, 4), (4, 5), (8, 5)):
            with self.subTest(configured=configured):
                calls = []
                graphs = _CFMGraphs(lambda **values: calls.append(values) or "eager", None, configured)
                values = inputs(unsupported)
                self.assertEqual(graphs(**values), "eager")
                self.assertIs(calls[0]["z_noise"], values["z_noise"])
                self.assertFalse(graphs._graphs)

    def test_capture_failure_disables_retry_and_preserves_eager(self):
        calls = []
        graphs = _CFMGraphs(lambda **values: calls.append(values) or "eager", None)
        attempts = []

        def failing_capture(*_):
            attempts.append(True)
            raise RuntimeError("driver does not support capture")

        graphs._capture = failing_capture
        with patch("nano_trial.runtime._log") as log:
            self.assertEqual(graphs(**inputs()), "eager")
            self.assertEqual(graphs(**inputs()), "eager")
        self.assertEqual(len(attempts), 1)
        self.assertEqual(len(calls), 2)
        log.assert_called_once()

    def test_alternative_shape_does_not_replace_cached_graph(self):
        graphs = _CFMGraphs(lambda **_: "eager", None)
        original = inputs()
        entry = (graphs._signature(original), None, None, None)
        graphs._graphs[1] = entry
        different = inputs()
        different["cond"].shape = (1, 8)
        self.assertEqual(graphs(**different), "eager")
        self.assertIs(graphs._graphs[1], entry)

    def test_capture_output_mismatch_uses_eager_and_keeps_no_graph(self):
        stream = SimpleNamespace(wait_stream=lambda _: None)
        graph = SimpleNamespace(replay=lambda: None, pool=lambda: "pool")
        torch = SimpleNamespace(
            equal=lambda output, reference: False,
            cuda=SimpleNamespace(
                Stream=lambda **_: stream, current_stream=lambda: stream,
                stream=lambda _: nullcontext(), synchronize=lambda _: None,
                CUDAGraph=lambda: graph, graph=lambda *_, **__: nullcontext(),
            ),
        )
        calls = []
        graphs = _CFMGraphs(lambda **values: calls.append(values) or "latents", torch)
        with patch("nano_trial.runtime._log") as log:
            self.assertEqual(graphs(**inputs()), "latents")
        self.assertFalse(graphs._graphs)
        self.assertFalse(graphs._enabled)
        self.assertIn("differs from eager", log.call_args.kwargs["message"])
        self.assertEqual(len(calls), 4)  # two warmups, capture and eager fallback

    def test_disabled_runtime_does_not_need_gpu_dependencies(self):
        with patch.dict(os.environ, {"NANO_CFM_GRAPH": "0"}):
            self.assertFalse(install_runtime())

    def test_runner_primes_both_shapes_after_load_and_is_idempotent(self):
        events = []

        class Runner:
            def init_model(self, *_):
                events.append("loaded")
                self.lora_config = None
                self._config = SimpleNamespace(max_num_seqs=2)
                self.model = SimpleNamespace(
                    feat_decoder=SimpleNamespace(forward=lambda **values: events.append(
                        (values["mu"].shape[0], [value.value for value in values.values()]))),
                    make_dummy_diffusion_inputs=lambda batch: inputs(batch, cuda=False),
                )

        torch = SimpleNamespace(inference_mode=nullcontext)
        _patch_runner(Runner, torch)
        patched = Runner.init_model
        _patch_runner(Runner, torch)
        self.assertIs(Runner.init_model, patched)
        Runner().init_model(None, "model")
        self.assertEqual(events, ["loaded", (2, [1, 1, 1, 2, 1]), (1, [1, 1, 1, 2, 1])])

    def test_runner_primes_all_configured_shapes_descending_before_returning(self):
        for configured, expected_batches in ((1, [1]), (3, [3, 2, 1]), (4, [4, 3, 2, 1]),
                                             (8, [4, 3, 2, 1]), (None, [2, 1])):
            with self.subTest(configured=configured):
                events = []

                class Runner:
                    def init_model(self, *_):
                        events.append("loaded")
                        self.lora_config = None
                        if configured is not None:
                            self._config = SimpleNamespace(max_num_seqs=configured)
                        self.model = SimpleNamespace(
                            feat_decoder=SimpleNamespace(forward=lambda **values: events.append(
                                (values["mu"].shape[0], [value.value for value in values.values()]))),
                            make_dummy_diffusion_inputs=lambda batch: inputs(batch, cuda=False),
                        )

                _patch_runner(Runner, SimpleNamespace(inference_mode=nullcontext))
                Runner().init_model(None, "model")
                self.assertEqual(events, ["loaded"] + [
                    (batch, [1, 1, 1, 2, 1]) for batch in expected_batches
                ])


if __name__ == "__main__":
    unittest.main()
