"""Train a compact template CNN on calibrated signal and correlated personal EEG residuals."""
from dataclasses import dataclass
from neural import PersonalConfig


@dataclass(frozen=True)
class SimulationConfig(PersonalConfig):
    sim_steps: int=360
    sim_batch: int=64
    sim_mix: float=.5
    sim_noise: float=1.
    sim_jitter: float=1.6
    sim_regularizer: float=.08
    sim_width: int=12
    sim_lr: float=.003
    sim_residual: float=.10
    time_weight: float=.2
    sim_scramble: float=0.
    sim_mix_noise: float=0.
    sim_row_prior: float=0.
    sim_colored: float=0.
