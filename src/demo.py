"""End-to-end demonstration of all Steane decoders in fast and real-time modes.

Run from project directory:
    python3 -m src.demo
"""

import time

import numpy as np

from src.decoders.bp import BPDecoder
from src.decoders.oracle_ml import OracleMLDecoder
from src.decoders.pomdp_exact import ExactSteanePOMDPDecoder
from src.decoders.sequential_bp import SequentialBPDecoder
from src.models.params import Params
from src.simulator.runner import run_episode


def _bits(arr: np.ndarray) -> str:
    return "".join(str(int(x)) for x in arr)


def main() -> None:
    # 1. Autonomous real-time background clock with NO decoder attached
    rt_params = Params(
        p_low=0.005,
        p_high=0.15,
        q_switch=0.03,
        init_high_prob=0.30,
        horizon=10,
        seed=7,
    )
    print("=== 1. Isolated Real-Time Hardware (15 ms background clock, no decoder) ===")
    unattended = run_episode(rt_params, decoder=None, tick_ms=15.0)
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

    # 2. Side-by-side comparison of all implemented decoders on persistent noise
    print("\n=== 2. Decoder Comparison (50 episodes x 200 cycles, persistent noise) ===")
    bench_cfg = dict(
        p_low=0.002, p_high=0.25, q_switch=0.002, init_high_prob=0.20, horizon=200
    )
    lineup = [
        ("One-Shot BP (Min-Weight)", lambda: BPDecoder(fallback="min_weight"), False),
        ("Sequential BP (Min-Weight)", lambda: SequentialBPDecoder(fallback="min_weight"), False),
        ("Sequential BP + OSD-0", lambda: SequentialBPDecoder(fallback="osd0"), False),
        ("Exact 128-State POMDP", ExactSteanePOMDPDecoder, False),
        ("Oracle ML (Upper Bound)", OracleMLDecoder, True),
    ]
    print(f"{'Decoder':28s} | {'Mean Lifetime':>14s} | {'Mean Reward':>12s} | {'Time (s)':>8s}")
    print("-" * 72)
    for label, factory, use_oracle in lineup:
        t0 = time.perf_counter()
        results = [
            run_episode(Params(**bench_cfg, seed=k), factory(), use_oracle=use_oracle)
            for k in range(50)
        ]
        dt = time.perf_counter() - t0
        mean_life = float(np.mean([r.lifetime for r in results]))
        mean_rew = float(np.mean([r.total_reward for r in results]))
        print(f"{label:28s} | {mean_life:10.2f}/200 | {mean_rew:12.2f} | {dt:8.2f}")


if __name__ == "__main__":
    main()
