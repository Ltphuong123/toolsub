import unittest
from types import SimpleNamespace
from unittest.mock import patch

from voxcpm.utils.cuda_memory import release_cuda_cache


class CudaMemoryPolicyTests(unittest.TestCase):
    def check(self, *, adaptive=True, force=False, unused_mb=100, reserved_mb=5000, fraction=.85, failed_stats=False):
        from voxcpm.utils import cuda_memory
        with patch.object(cuda_memory.torch.cuda, "memory_reserved", return_value=reserved_mb*1024**2,
                          side_effect=RuntimeError("unavailable") if failed_stats else None), \
             patch.object(cuda_memory.torch.cuda, "memory_allocated", return_value=(reserved_mb-unused_mb)*1024**2), \
             patch.object(cuda_memory.torch.cuda, "get_device_properties", return_value=SimpleNamespace(total_memory=8192*1024**2)), \
             patch.object(cuda_memory.torch.cuda, "get_per_process_memory_fraction", return_value=fraction), \
             patch.object(cuda_memory.torch.cuda, "empty_cache") as empty:
            result=release_cuda_cache("cuda:0",enabled=True,adaptive=adaptive,force=force)
            self.assertEqual(empty.call_count,int(result))
            return result

    def test_small_warm_pool_is_retained_but_large_or_budget_pressure_is_released(self):
        self.assertFalse(self.check())
        self.assertTrue(self.check(unused_mb=512))
        self.assertTrue(self.check(reserved_mb=6800))

    def test_denoising_forced_cleanup_and_legacy_mode_still_release(self):
        self.assertTrue(self.check(force=True))
        self.assertTrue(self.check(adaptive=False))
        self.assertTrue(self.check(failed_stats=True))

    def test_cpu_and_disabled_policy_do_not_touch_cuda(self):
        from voxcpm.utils import cuda_memory
        with patch.object(cuda_memory.torch.cuda,"empty_cache") as empty, patch.object(cuda_memory.torch.cuda,"memory_reserved") as stats:
            self.assertFalse(release_cuda_cache("cpu",enabled=True,adaptive=True))
            self.assertFalse(release_cuda_cache("cuda",enabled=False,adaptive=True))
            stats.assert_not_called();empty.assert_not_called()

    def test_bare_cuda_resolves_current_index_before_reading_memory_fraction(self):
        from voxcpm.utils import cuda_memory
        with patch.object(cuda_memory.torch.cuda,"current_device",return_value=2), \
             patch.object(cuda_memory.torch.cuda,"memory_reserved",return_value=1000), \
             patch.object(cuda_memory.torch.cuda,"memory_allocated",return_value=900), \
             patch.object(cuda_memory.torch.cuda,"get_device_properties",return_value=SimpleNamespace(total_memory=8192*1024**2)), \
             patch.object(cuda_memory.torch.cuda,"get_per_process_memory_fraction",return_value=.85) as fraction:
            self.assertFalse(release_cuda_cache("cuda",enabled=True,adaptive=True))
            fraction.assert_called_once_with(cuda_memory.torch.device("cuda:2"))
