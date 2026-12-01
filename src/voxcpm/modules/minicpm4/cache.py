from typing import List, Tuple
import torch


class StaticKVCache:
    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        dim_kv_head: int,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        max_length: int = 8192,
    ):
        self.max_length = max_length
        self.num_layers = num_layers

        self.kv_cache = torch.zeros(
            2,
            num_layers,
            batch_size,
            num_kv_heads,
            max_length,
            dim_kv_head,
            device=device,
            dtype=dtype,
        )
        self.current_length = 0
        self.attention_length = max_length

    def bound_attention(self, required_length: int, minimum: int = 0):
        """Keep storage stable, but omit masked future slots from attention.

        The bound covers the full prefill and the complete generation limit,
        not an estimate of where speech will stop. Long inputs retain capacity.
        """
        length = self.max_length
        if minimum > 0 and 0 < required_length <= self.max_length:
            length = min(self.max_length, max(minimum, 1 << (required_length - 1).bit_length()))
        self.attention_length = length

    def get_layer_cache(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return (self.kv_cache[0, layer_idx, :, :, :self.attention_length, :],
                self.kv_cache[1, layer_idx, :, :, :self.attention_length, :])

    def step(self) -> int:
        if self.current_length >= self.attention_length:
            raise ValueError("KV cache is full")

        ret = self.current_length
        self.current_length += 1
        return ret

    def fill_caches(self, kv_caches: List[Tuple[torch.Tensor, torch.Tensor]]):
        self.current_length = kv_caches[0][0].size(2)
        self.kv_cache.zero_()
        for i in range(self.num_layers):
            self.kv_cache[0, i, :, :, : self.current_length, :] = kv_caches[i][0]
            self.kv_cache[1, i, :, :, : self.current_length, :] = kv_caches[i][1]
