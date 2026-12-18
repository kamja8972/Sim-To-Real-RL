"""Deterministic RNG per engine_spec §E8. MUST match engine-core/src/rng.rs bit-exactly.

splitmix64 stream + Box-Muller gaussian. All integer math mod 2^64.
Consumption order is fixed by the spec; changing this file changes spec version.
"""
from __future__ import annotations

import math

MASK64 = (1 << 64) - 1
GOLDEN = 0x9E3779B97F4A7C15
TWO_POW_M53 = 2.0 ** -53
TWO_POW_M53_AS_U64_MIN = 1  # u1 floor guard


def mix64(x: int) -> int:
    """One splitmix64 mixing round of an arbitrary integer -> 64-bit state value."""
    x &= MASK64
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return z ^ (z >> 31)


def derive_episode_seed(base_seed: int, episode_id: int) -> int:
    """seed_ep = mix64(base_seed XOR episode_id); the result becomes the stream state."""
    return mix64((base_seed ^ (episode_id & MASK64)) & MASK64)


class SplitMix64:
    """Stream: state += GOLDEN each draw; output = mix of new state."""

    __slots__ = ("state",)

    def __init__(self, state: int) -> None:
        self.state = state & MASK64

    def next_u64(self) -> int:
        self.state = (self.state + GOLDEN) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return z ^ (z >> 31)

    def next_f64(self) -> float:
        """Uniform [0, 1): (u64 >> 11) * 2^-53."""
        return (self.next_u64() >> 11) * TWO_POW_M53

    def next_gauss(self) -> float:
        """Box-Muller z1; consumes exactly 2 uniforms. u1 floored at 2^-53."""
        u1 = self.next_f64()
        u2 = self.next_f64()
        if u1 < TWO_POW_M53_AS_U64_MIN * TWO_POW_M53:
            u1 = TWO_POW_M53
        return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)

    def uniform(self, low: float, high: float) -> float:
        return low + self.next_f64() * (high - low)

    def uniform_int(self, low: int, high: int) -> int:
        """Uniform integer in [low, high] inclusive."""
        span = high - low + 1
        v = low + int(self.next_f64() * span)
        return min(max(v, low), high)

    def choice_index(self, n: int) -> int:
        return self.uniform_int(0, n - 1)
