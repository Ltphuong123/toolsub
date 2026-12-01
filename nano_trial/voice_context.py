"""Reusable voice inputs for the persistent worker, independent of CUDA."""
from __future__ import annotations

from collections import OrderedDict
import math
from pathlib import Path


def concurrency_value(value):
    if type(value) is not int or value not in {2, 3, 4}:
        raise ValueError("Nano chỉ hỗ trợ lựa chọn 2, 3 hoặc 4 câu song song.")
    return value


def _fingerprint(path):
    info = path.stat()
    return (str(path), info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


class VoiceContext:
    """Replace idle request settings without loading the model again.

    The encoder returns serialized latents. A small LRU retains only reference
    features; generated audio is always new. File metadata participates in the
    key so replacing/editing an existing saved voice invalidates its features.
    """

    def __init__(self, encode, capacity, cache_size=4):
        self.capacity = concurrency_value(capacity)
        if type(cache_size) is not int or cache_size < 1:
            raise ValueError("The reference cache size must be a positive integer.")
        self._encode = encode
        self._cache_size = cache_size
        self._cache = OrderedDict()
        self.config = {"reference": None, "transcript": "", "use_prompt_text": False,
                       "cfg": 2.0, "seed": 42, "concurrency": self.capacity}
        self.latents = None

    async def configure(self, values):
        updated = {**self.config, **{key: values[key] for key in self.config if key in values}}
        concurrency = concurrency_value(updated["concurrency"])
        if concurrency > self.capacity:
            raise ValueError("Số câu song song vượt dung lượng Nano đã nạp.")
        if (not isinstance(updated["transcript"], str)
                or type(updated["use_prompt_text"]) is not bool
                or type(updated["seed"]) is not int or not 0 <= updated["seed"] <= 4294967295
                or type(updated["cfg"]) not in {int, float}
                or not math.isfinite(updated["cfg"]) or not 1 <= updated["cfg"] <= 3):
            raise ValueError("Cấu hình giọng mẫu Nano không hợp lệ.")
        latents = None
        reference = updated["reference"]
        if reference is not None:
            path = Path(reference).resolve(strict=True)
            key = _fingerprint(path)
            if key in self._cache:
                latents = self._cache[key]
                self._cache.move_to_end(key)
            else:
                data = path.read_bytes()
                latents = await self._encode(data, "wav")
                if _fingerprint(path) != key:
                    raise ValueError("Giọng mẫu đã thay đổi khi đang mã hóa; hãy thử lại.")
                self._cache[key] = latents
                while len(self._cache) > self._cache_size:
                    self._cache.popitem(last=False)
            updated["reference"] = str(path)
        self.config, self.latents = updated, latents

    def require_voice(self):
        if self.latents is None:
            raise ValueError("Nano đã nạp mô hình; hãy chọn giọng đọc trước khi tạo phụ đề.")

