from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Flat simulation configuration."""

    p_low: float = 0.003
    p_high: float = 0.15
    q_switch: float = 0.01
    init_high_prob: float = 0.25
    r_survive: float = 1.0
    c_logical: float = 100.0
    horizon: int = 200
    seed: int | None = 42

    def __post_init__(self) -> None:
        if not (0.0 <= self.p_low < self.p_high <= 0.5):
            raise ValueError("Require 0 <= p_low < p_high <= 0.5.")
        if not (0.0 <= self.q_switch <= 1.0):
            raise ValueError("Require 0 <= q_switch <= 1.")
        if not (0.0 <= self.init_high_prob <= 1.0):
            raise ValueError("Require 0 <= init_high_prob <= 1.")
        if self.r_survive <= 0.0 or self.c_logical <= 0.0:
            raise ValueError("r_survive and c_logical must be > 0.")
        if self.horizon < 1:
            raise ValueError("horizon must be >= 1.")
