from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CycleLog:
    """Ground-truth audit record of a single completed protection cycle."""

    cycle: int
    elapsed_ms: float
    theta: np.ndarray  # {0 (low), 1 (high)}^7
    delta_e: np.ndarray  # {0, 1}^7 environmental noise added at cycle start
    e_start: np.ndarray  # {0, 1}^7 physical error before correction
    syndrome: np.ndarray  # {0, 1}^3 public syndrome o_t
    action: np.ndarray  # {0, 1}^7 net recovery applied during cycle
    acted: bool  # False if tick passed unattended / missed deadline
    e_end: np.ndarray  # {0, 1}^7 residual error before logical reset
    logical_failed: bool  # ell_{t+1} == 1 (exact Section 2 POMDP state)
    corrupted: bool  # True if ideal readout of e_end flips logical bit
    reward: float  # Section 2 step reward R_t


@dataclass(frozen=True)
class EpisodeResult:
    """Result summary for one horizon-T episode (sync or real-time)."""

    lifetime: int  # Cycles survived before POMDP logical failure
    readout_lifetime: int  # Cycles survived before readout corruption
    total_reward: float
    missed_cycles: int  # Cycles where no correction arrived before next tick
    late_actions: int  # Corrections that landed on a later cycle than read
    logs: tuple[CycleLog, ...]
