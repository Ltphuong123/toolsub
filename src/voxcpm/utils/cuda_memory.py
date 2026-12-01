"""Retain small CUDA allocation pools between cues, releasing under pressure."""
import torch


def release_cuda_cache(device, *, enabled, adaptive=False, force=False):
    if not enabled or not str(device).startswith("cuda"):
        return False
    release = True
    if adaptive and not force:
        try:
            target = torch.device(device)
            if target.index is None:
                target = torch.device("cuda", torch.cuda.current_device())
            reserved = torch.cuda.memory_reserved(target)
            allocated = torch.cuda.memory_allocated(target)
            budget = (torch.cuda.get_device_properties(target).total_memory
                      * torch.cuda.get_per_process_memory_fraction(target))
            release = reserved - allocated >= 512 * 1024**2 or reserved >= budget * .96
        except (RuntimeError, AttributeError, ValueError):
            # Older runtimes retain the previous conservative behaviour.
            release = True
    if release:
        torch.cuda.empty_cache()
    return release
