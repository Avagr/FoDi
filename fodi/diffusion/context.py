"""Per-step context handed to noisers.

`NoisingContext` is the read-only view the trainer hands the noiser chain each
step: the step counter and an optionally seeded RNG.
"""
import dataclasses
from typing import Optional

import torch

_MASK64 = (1 << 64) - 1


def _splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & _MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (x ^ (x >> 31)) & _MASK64


def derive_noising_seed(base_seed: int, global_step: int, rank: int) -> int:
    """Deterministic per-(run, step, rank) seed for the noising generator

    Noisers draw a data-dependent number of samples per step, so resumable noising
    reseeds the generator from this every step instead of checkpointing generator
    state — a resumed run replays exactly the draws an uninterrupted run would
    make. Non-negative and below 2**63 (`torch.Generator.manual_seed` takes a
    signed 64-bit value).
    """
    x = base_seed & _MASK64
    for part in (global_step, rank):
        x = _splitmix64(x ^ _splitmix64(part & _MASK64))
    return x & ((1 << 63) - 1)


@dataclasses.dataclass
class NoisingContext:
    """What a noiser may read beyond the batch itself"""

    global_step: int = 0
    generator: Optional[torch.Generator] = None
    """Seeded RNG for all noising randomness; None draws from the global stream"""

    def rand(self, *size: int, device=None, dtype: torch.dtype = torch.float) -> torch.Tensor:
        """`torch.rand` through this context's generator (global RNG when unseeded)"""
        if device is None and self.generator is not None:
            device = self.generator.device
        return torch.rand(*size, dtype=dtype, device=device, generator=self.generator)

    def rand_like(self, t: torch.Tensor, dtype: torch.dtype = torch.float) -> torch.Tensor:
        return torch.rand(t.shape, dtype=dtype, device=t.device, generator=self.generator)
