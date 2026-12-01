"""Attention bounds reserve the entire original loop and respect graph state."""
import unittest

import torch

from voxcpm.modules.minicpm4.cache import StaticKVCache
from voxcpm.utils.cuda_graph import GraphedEstimator


class AttentionWindowTests(unittest.TestCase):
    def test_bound_retains_storage_and_all_required_positions(self):
        cache = StaticKVCache(2, 1, 4, 1, "cpu", torch.float32, max_length=64)
        pointer = cache.kv_cache.data_ptr()
        cache.bound_attention(19, minimum=8)
        self.assertEqual(cache.attention_length, 32)
        key, value = cache.get_layer_cache(1)
        self.assertEqual(key.shape, (1, 1, 32, 4))
        self.assertEqual(cache.kv_cache.data_ptr(), pointer)
        key[:, :, 31, :] = 7
        self.assertEqual(float(cache.kv_cache[0, 1, 0, 0, 31, 0]), 7)
        self.assertEqual(value.shape, key.shape)
        cache.current_length = 19
        for expected in range(19, 32):
            self.assertEqual(cache.step(), expected)
        with self.assertRaisesRegex(ValueError, "full"):
            cache.step()
        cache.bound_attention(60, minimum=8)
        self.assertEqual(cache.attention_length, 64)
        self.assertEqual(cache.step(), 32)
        self.assertEqual(cache.kv_cache.data_ptr(), pointer)

    def test_zero_default_and_long_input_do_not_reduce_capacity(self):
        cache = StaticKVCache(1, 1, 4, 1, "cpu", torch.float32, max_length=64)
        for required, minimum, expected in [(10, 0, 64), (10, 4096, 64), (65, 8, 64), (0, 8, 64), (16, 8, 16), (17, 8, 32)]:
            cache.bound_attention(required, minimum)
            self.assertEqual(cache.attention_length, expected)

    def test_attention_ignores_only_masked_future_and_keeps_all_past(self):
        torch.manual_seed(50)
        q = torch.randn(1, 2, 1, 4)
        k, v = torch.randn(1, 1, 64, 4), torch.randn(1, 1, 64, 4)
        def attend(length):
            return torch.nn.functional.scaled_dot_product_attention(q, k[:, :, :length], v[:, :, :length],
                attn_mask=(torch.arange(length) <= 12).view(1, 1, 1, -1), enable_gqa=True)
        expected = attend(64)
        torch.testing.assert_close(attend(16), expected)
        k[:, :, 16:] = 1e5
        v[:, :, 16:] = -1e5
        torch.testing.assert_close(attend(16), attend(64))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_graph_context_change_recaptures_instead_of_replaying_old_view(self):
        state = {"length": 16}
        cache = torch.ones(1, 64, device="cuda")
        def original(value):
            return (cache[:, :state["length"]] * value).sum(dim=1)
        graph = GraphedEstimator(original, context_key=lambda: state["length"])
        value = torch.ones(1, device="cuda")
        for length in [16, 32, 64, 16]:
            state["length"] = length
            result = graph(value)
            self.assertTrue(torch.equal(result, original(value)))
            self.assertFalse(graph.disabled)
            self.assertEqual(graph.signature[1], length)
        self.assertEqual(float(result.item()), 16)


if __name__ == "__main__":
    unittest.main()
