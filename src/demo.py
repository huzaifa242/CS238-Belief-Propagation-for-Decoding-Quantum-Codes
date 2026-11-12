"""Minimal demonstration (real-time & fast batch modes).

Run from project directory:
    python3 -m demo
"""

import time

import numpy as np

from src.clients.base_decoder import BaseDecoder
from src.clients.quantum_client import QuantumClient
from src.models.params import Params
from src.simulator.quantum_memory import run_episode


class SingleBitLookupDecoder(BaseDecoder):
    """Minimal example decoder using ONLY the public `QuantumClient` API."""

    def __init__(self, delay_ms: float = 0.0) -> None:
        self.delay_ms = delay_ms

    def decode(self, syndrome: np.ndarray, client: QuantumClient) -> np.ndarray:
        if self.delay_ms > 0.0:
            time.sleep(self.delay_ms / 1000.0)
        return client.code.min_weight_recovery(syndrome)


def _bits(arr: np.ndarray) -> str:
    return "".join(str(int(x)) for x in arr)


def main() -> None:
    params = Params(
        p_low=0.005,
        p_high=0.15,
        q_switch=0.03,
        init_high_prob=0.30,
        horizon=10,
        seed=7,
    )

    # 1. Autonomous real-time background clock with NO decoder attached
    print(
        "=== 1. Isolated Real-Time Hardware (15 ms background clock, no"
        " decoder) ==="
    )
    unattended = run_episode(params, decoder=None, tick_ms=15.0)
    print(
        f"{'Cycle':>5} | {'ms':>6} | {'Regimes':>7} | {'Zap':>7} | {'e_end':>7} |"
        f" {'Syndrome':>8} | {'Safe?'}"
    )
    for lg in unattended.logs:
        reg = "".join("H" if x else "." for x in lg.theta)
        print(
            f"{lg.cycle:>5} | {lg.elapsed_ms:6.1f} | {reg} | {_bits(lg.delta_e)} | "
            f"{_bits(lg.e_end)} |   ({_bits(lg.syndrome)})  |"
            f" {'NO' if lg.corrupted else 'YES'}"
        )

    # 2. Fast vs. Slow decoder against a 10 ms real-time clock
    print(
        "\n=== 2. Real-Time Latency Check (10 ms clock, 25 cycles x 5 runs) ==="
    )
    rt_fast = [
        run_episode(
            Params(p_low=0.005, init_high_prob=0.35, horizon=25, seed=100 + k),
            SingleBitLookupDecoder(),
            tick_ms=10.0,
        )
        for k in range(5)
    ]
    rt_slow = [
        run_episode(
            Params(p_low=0.005, init_high_prob=0.35, horizon=25, seed=100 + k),
            SingleBitLookupDecoder(delay_ms=28.0),
            tick_ms=10.0,
        )
        for k in range(5)
    ]
    print(
        "Fast Decoder (0 ms delay)  -> Missed:"
        f" {np.mean([r.missed_cycles for r in rt_fast]):4.1f}, Late:"
        f" {np.mean([r.late_actions for r in rt_fast]):4.1f}, Readout Lifetime:"
        f" {np.mean([r.readout_lifetime for r in rt_fast]):5.2f}/25"
    )
    print(
        "Slow Decoder (28 ms delay) -> Missed:"
        f" {np.mean([r.missed_cycles for r in rt_slow]):4.1f}, Late:"
        f" {np.mean([r.late_actions for r in rt_slow]):4.1f}, Readout Lifetime:"
        f" {np.mean([r.readout_lifetime for r in rt_slow]):5.2f}/25"
    )

    # 3. Same decoder running in fast deterministic mode (no sleep overhead)
    t0 = time.perf_counter()
    batch = [
        run_episode(
            Params(horizon=100, seed=k), SingleBitLookupDecoder(), tick_ms=None
        )
        for k in range(200)
    ]
    dt_ms = (time.perf_counter() - t0) * 1000.0
    print(
        f"\n=== 3. Fast Batch Mode (200 episodes x 100 cycles ran in {dt_ms:.0f}"
        " ms) ===\nMean POMDP Lifetime:"
        f" {np.mean([r.lifetime for r in batch]):.2f} cycles | Mean Reward:"
        f" {np.mean([r.total_reward for r in batch]):.2f}"
    )


if __name__ == "__main__":
    main()
