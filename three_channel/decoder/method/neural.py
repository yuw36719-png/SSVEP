"""Learn stimulus-to-stimulus harmonic transfer from held-out targets inside calibration."""
from dataclasses import dataclass
from response import ResponseConfig


@dataclass(frozen=True)
class PersonalConfig(ResponseConfig):
    hidden: int = 24
    steps: int = 150
    mix: float = .65
    learned_shift_ms: float = 6.
    kernel_strength: float = 1.4
    positioned: bool = True
    seed: int = 20261127
    device: str = "cuda"
    discriminative: float = .18
    neighbor: float = .5
