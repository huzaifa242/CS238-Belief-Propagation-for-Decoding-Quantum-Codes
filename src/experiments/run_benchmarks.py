"""Reproducible benchmark suite for Experiments 1-5 of the AA228/CS238 project.

Runs paired-seed Monte Carlo evaluations comparing:
  - Raw One-Shot BP (no fallback)
  - One-Shot BP + Min-Weight fallback
  - Sequential BP + Min-Weight fallback
  - Sequential BP + OSD-0 post-processing
  - Exact 128-State Steane POMDP belief-space decoder
  - Idealized Oracle ML baseline

Usage:
    python3 -m src.experiments.run_benchmarks --quick --out results
    python3 -m src.experiments.run_benchmarks --episodes 1000 --out results
    python3 -m src.experiments.run_benchmarks --only exp1 exp3 --episodes 500
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import csv
from dataclasses import replace
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from src.clients.base_decoder import BaseDecoder
from src.clients.quantum_client import QuantumClient
from src.decoders.bp import BPDecoder
from src.decoders.oracle_ml import OracleMLDecoder
from src.decoders.pomdp_exact import ExactSteanePOMDPDecoder
from src.decoders.sequential_bp import SequentialBPDecoder
from src.models.params import Params
from src.models.steancode import SteaneCode
from src.simulator.runner import run_episode

MODERATE_PARAMS = Params(
    p_low=0.003, p_high=0.15, q_switch=0.01, init_high_prob=0.25, horizon=200, seed=0
)
PERSISTENT_PARAMS = Params(
    p_low=0.002, p_high=0.25, q_switch=0.002, init_high_prob=0.20, horizon=200, seed=0
)


class _ParamsOverrideClient:
    """Proxy wrapping a `QuantumClient` with misspecified `Params` for Exp 4c."""

    def __init__(self, inner: QuantumClient, assumed_params: Params) -> None:
        self._inner = inner
        self._assumed = assumed_params

    @property
    def params(self) -> Params:
        return self._assumed

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _MisspecifiedDecoder(BaseDecoder):
    """Runs an inner decoder believing `assumed_params` while true env uses real params."""

    def __init__(self, inner: BaseDecoder, assumed_params: Params) -> None:
        self.inner = inner
        self.assumed_params = assumed_params

    def reset(self, client: QuantumClient) -> None:
        proxy = _ParamsOverrideClient(client, self.assumed_params)
        self.inner.reset(proxy)  # type: ignore[arg-type]

    def decode(self, syndrome: np.ndarray, client: QuantumClient) -> np.ndarray:
        return self.inner.decode(
            syndrome,
            _ParamsOverrideClient(client, self.assumed_params),  # type: ignore[arg-type]
        )


class _BeliefRecorder(BaseDecoder):
    """Wraps SequentialBPDecoder or ExactSteanePOMDPDecoder to log per-cycle regime beliefs."""

    def __init__(self, inner: SequentialBPDecoder | ExactSteanePOMDPDecoder) -> None:
        self.inner = inner
        self.history: list[np.ndarray] = []

    def reset(self, client: QuantumClient) -> None:
        self.inner.reset(client)
        self.history = []

    def decode(self, syndrome: np.ndarray, client: QuantumClient) -> np.ndarray:
        action = self.inner.decode(syndrome, client)
        if isinstance(self.inner, SequentialBPDecoder):
            self.history.append(self.inner.high.copy())
        else:
            self.history.append(self.inner.marginal_high.copy())
        return action


class _SlowDelayDecoder(BaseDecoder):
    """Simulates a compute-bound decoder (e.g. O(2^n) scaling) for Exp 5 real-time tests."""

    def __init__(self, inner: BaseDecoder, delay_ms: float) -> None:
        self.inner = inner
        self.delay_ms = delay_ms

    def reset(self, client: QuantumClient) -> None:
        self.inner.reset(client)

    def decode(self, syndrome: np.ndarray, client: QuantumClient) -> np.ndarray:
        action = self.inner.decode(syndrome, client)
        if self.delay_ms > 0.0:
            time.sleep(self.delay_ms / 1000.0)
        return action


def _ci95(values: np.ndarray) -> float:
    if len(values) <= 1:
        return 0.0
    return float(1.96 * np.std(values, ddof=1) / np.sqrt(len(values)))


def evaluate_decoder(
    base_params: Params,
    decoder_factory: Callable[[], BaseDecoder] | None,
    *,
    episodes: int,
    use_oracle: bool = False,
    tick_ms: float | None = None,
    seed_offset: int = 0,
    include_curves: bool = False,
) -> dict[str, Any]:
    """Evaluates a decoder across `episodes` paired seeds and aggregates metrics."""
    horizon = base_params.horizon
    lifetimes = np.zeros(episodes, dtype=float)
    readout_lifetimes = np.zeros(episodes, dtype=float)
    rewards = np.zeros(episodes, dtype=float)
    full_surv = np.zeros(episodes, dtype=float)
    clear_rates = np.zeros(episodes, dtype=float)
    missed = np.zeros(episodes, dtype=float)
    late = np.zeros(episodes, dtype=float)

    alive_counts = np.zeros(horizon, dtype=float)
    readout_alive_counts = np.zeros(horizon, dtype=float)

    total_fallbacks = 0
    total_nonzero = 0
    t_start = time.perf_counter()

    for ep in range(episodes):
        ep_params = replace(base_params, seed=seed_offset + ep)
        decoder = decoder_factory() if decoder_factory is not None else None
        res = run_episode(ep_params, decoder, tick_ms=tick_ms, use_oracle=use_oracle)

        lifetimes[ep] = res.lifetime
        readout_lifetimes[ep] = res.readout_lifetime
        rewards[ep] = res.total_reward
        full_surv[ep] = 1.0 if res.lifetime == horizon else 0.0
        missed[ep] = res.missed_cycles
        late[ep] = res.late_actions

        cleared = sum(1 for lg in res.logs if not np.any((SteaneCode.H @ lg.e_end) % 2))
        clear_rates[ep] = cleared / max(1, len(res.logs))

        if include_curves:
            for t_idx, lg in enumerate(res.logs):
                if not lg.logical_failed:
                    alive_counts[t_idx] += 1.0
            readout_alive_counts[: res.readout_lifetime] += 1.0

        if isinstance(decoder, BPDecoder):
            total_fallbacks += decoder.fallback_count
            total_nonzero += decoder.nonzero_syndrome_count

    wall_s = time.perf_counter() - t_start
    out: dict[str, Any] = {
        "episodes": episodes,
        "horizon": horizon,
        "mean_lifetime": float(np.mean(lifetimes)),
        "ci95_lifetime": _ci95(lifetimes),
        "mean_readout_lifetime": float(np.mean(readout_lifetimes)),
        "ci95_readout_lifetime": _ci95(readout_lifetimes),
        "mean_reward": float(np.mean(rewards)),
        "ci95_reward": _ci95(rewards),
        "full_survival_rate": float(np.mean(full_surv)),
        "syndrome_clear_rate": float(np.mean(clear_rates)),
        "fallback_rate": (
            float(total_fallbacks / total_nonzero) if total_nonzero > 0 else None
        ),
        "mean_missed_cycles": float(np.mean(missed)),
        "mean_late_actions": float(np.mean(late)),
        "ms_per_cycle": float((wall_s * 1000.0) / max(1, episodes * horizon)),
    }
    if include_curves:
        out["survival_curve"] = (alive_counts / episodes).tolist()
        out["readout_survival_curve"] = (readout_alive_counts / episodes).tolist()
    return out


def _standard_decoders() -> list[tuple[str, Callable[[], BaseDecoder], bool]]:
    return [
        ("raw_bp", lambda: BPDecoder(fallback="none"), False),
        ("oneshot_bp", lambda: BPDecoder(fallback="min_weight"), False),
        ("seq_bp_min_weight", lambda: SequentialBPDecoder(fallback="min_weight"), False),
        ("seq_bp_osd0", lambda: SequentialBPDecoder(fallback="osd0"), False),
        ("exact_pomdp", ExactSteanePOMDPDecoder, False),
        ("oracle_ml", OracleMLDecoder, True),
    ]


def run_exp1_canonical(episodes: int) -> dict[str, Any]:
    """Experiment 1: Main benchmark survival curves, lifetimes, and POMDP returns."""
    regimes = {
        "moderate_persistence": MODERATE_PARAMS,
        "strong_persistence": PERSISTENT_PARAMS,
    }
    results: dict[str, Any] = {}
    for regime_name, params in regimes.items():
        regime_out: dict[str, Any] = {"params": params.__dict__, "decoders": {}}
        for name, factory, use_oracle in _standard_decoders():
            regime_out["decoders"][name] = evaluate_decoder(
                params,
                factory,
                episodes=episodes,
                use_oracle=use_oracle,
                include_curves=True,
            )
        results[regime_name] = regime_out
    return results


def run_exp2_belief_tracking(episodes: int) -> dict[str, Any]:
    """Experiment 2: Single-episode belief trajectory + aggregate Brier/accuracy metrics."""
    # Find an informative seed with multiple regime switches for visualization.
    traj_seed = 7
    traj_params = replace(PERSISTENT_PARAMS, q_switch=0.01, horizon=200, seed=traj_seed)
    seq_rec = _BeliefRecorder(SequentialBPDecoder(fallback="osd0"))
    pomdp_rec = _BeliefRecorder(ExactSteanePOMDPDecoder())
    seq_res = run_episode(traj_params, seq_rec)
    run_episode(traj_params, pomdp_rec)

    true_theta = np.array([lg.theta for lg in seq_res.logs], dtype=int)
    seq_beliefs = np.array(seq_rec.history, dtype=float)
    pomdp_beliefs = np.array(pomdp_rec.history, dtype=float)

    # Aggregate belief tracking quality across episodes for both regimes.
    agg_eps = min(episodes, 150)
    aggregate: dict[str, Any] = {}
    for label, base_p in [
        ("moderate_persistence", MODERATE_PARAMS),
        ("strong_persistence", PERSISTENT_PARAMS),
    ]:
        seq_brier, pomdp_brier = [], []
        seq_acc, pomdp_acc = [], []
        for ep in range(agg_eps):
            ep_p = replace(base_p, seed=ep)
            sr = _BeliefRecorder(SequentialBPDecoder(fallback="osd0"))
            pr = _BeliefRecorder(ExactSteanePOMDPDecoder())
            res_s = run_episode(ep_p, sr)
            run_episode(ep_p, pr)

            theta_mat = np.array([lg.theta for lg in res_s.logs], dtype=float)
            sb = np.array(sr.history, dtype=float)
            pb = np.array(pr.history, dtype=float)

            seq_brier.append(float(np.mean((sb - theta_mat) ** 2)))
            pomdp_brier.append(float(np.mean((pb - theta_mat) ** 2)))
            seq_acc.append(float(np.mean((sb >= 0.5) == (theta_mat >= 0.5))))
            pomdp_acc.append(float(np.mean((pb >= 0.5) == (theta_mat >= 0.5))))

        aggregate[label] = {
            "episodes": agg_eps,
            "seq_bp_brier": float(np.mean(seq_brier)),
            "exact_pomdp_brier": float(np.mean(pomdp_brier)),
            "seq_bp_accuracy": float(np.mean(seq_acc)),
            "exact_pomdp_accuracy": float(np.mean(pomdp_acc)),
        }

    return {
        "trajectory": {
            "params": traj_params.__dict__,
            "true_theta": true_theta.tolist(),
            "seq_bp_belief": np.round(seq_beliefs, 4).tolist(),
            "exact_pomdp_belief": np.round(pomdp_beliefs, 4).tolist(),
        },
        "aggregate": aggregate,
    }


def run_exp3_q_sweep(episodes: int) -> dict[str, Any]:
    """Experiment 3: Sweep regime switching probability q_switch across persistence scales."""
    q_values = [0.0005, 0.002, 0.005, 0.01, 0.03, 0.05, 0.1, 0.25, 0.5]
    decoders = [
        ("oneshot_bp", lambda: BPDecoder(fallback="min_weight"), False),
        ("seq_bp_min_weight", lambda: SequentialBPDecoder(fallback="min_weight"), False),
        ("seq_bp_osd0", lambda: SequentialBPDecoder(fallback="osd0"), False),
        ("exact_pomdp", ExactSteanePOMDPDecoder, False),
        ("oracle_ml", OracleMLDecoder, True),
    ]
    sweep: dict[str, list[dict[str, Any]]] = {name: [] for name, _, _ in decoders}

    for q in q_values:
        params = replace(PERSISTENT_PARAMS, q_switch=q)
        for name, factory, use_oracle in decoders:
            metrics = evaluate_decoder(params, factory, episodes=episodes, use_oracle=use_oracle)
            metrics["q_switch"] = q
            sweep[name].append(metrics)

    return {"base_params": PERSISTENT_PARAMS.__dict__, "q_values": q_values, "series": sweep}


def run_exp4_contrast_ablations_misspec(episodes: int) -> dict[str, Any]:
    """Experiment 4: (a) p_high contrast sweep, (b) BP/fallback ablations, (c) misspecification."""
    # 4a: Contrast sweep over p_high with fixed p_low = 0.003, q = 0.002
    p_low = 0.003
    p_high_values = [0.02, 0.05, 0.08, 0.12, 0.15, 0.20, 0.25]
    cold_odds = p_low / (1.0 - p_low)
    crossover_p_high = float(np.sqrt(cold_odds) / (1.0 + np.sqrt(cold_odds)))

    contrast_decoders = [
        ("oneshot_bp", lambda: BPDecoder(fallback="min_weight"), False),
        ("seq_bp_osd0", lambda: SequentialBPDecoder(fallback="osd0"), False),
        ("exact_pomdp", ExactSteanePOMDPDecoder, False),
        ("oracle_ml", OracleMLDecoder, True),
    ]
    contrast_series: dict[str, list[dict[str, Any]]] = {
        name: [] for name, _, _ in contrast_decoders
    }
    for p_high in p_high_values:
        params = Params(
            p_low=p_low, p_high=p_high, q_switch=0.002, init_high_prob=0.20, horizon=200, seed=0
        )
        for name, factory, use_oracle in contrast_decoders:
            metrics = evaluate_decoder(params, factory, episodes=episodes, use_oracle=use_oracle)
            metrics["p_high"] = p_high
            contrast_series[name].append(metrics)

    # 4b: BP & post-processing ablations on strong persistence
    ablation_configs: list[tuple[str, Callable[[], BaseDecoder]]] = [
        ("oneshot_raw", lambda: BPDecoder(fallback="none", iterations=10)),
        ("oneshot_min_weight", lambda: BPDecoder(fallback="min_weight", iterations=10)),
        ("oneshot_osd0", lambda: BPDecoder(fallback="osd0", iterations=10)),
        ("seq_raw", lambda: SequentialBPDecoder(fallback="none", iterations=10)),
        ("seq_min_weight", lambda: SequentialBPDecoder(fallback="min_weight", iterations=10)),
        ("seq_osd0_iter2", lambda: SequentialBPDecoder(fallback="osd0", iterations=2)),
        ("seq_osd0_iter5", lambda: SequentialBPDecoder(fallback="osd0", iterations=5)),
        ("seq_osd0_iter10", lambda: SequentialBPDecoder(fallback="osd0", iterations=10)),
        ("seq_osd0_iter20", lambda: SequentialBPDecoder(fallback="osd0", iterations=20)),
        (
            "seq_osd0_stop_early",
            lambda: SequentialBPDecoder(fallback="osd0", iterations=10, stop_early=True),
        ),
    ]
    ablations = {
        label: evaluate_decoder(PERSISTENT_PARAMS, factory, episodes=episodes)
        for label, factory in ablation_configs
    }

    # 4c: Parameter misspecification sensitivity (true env = PERSISTENT_PARAMS)
    scales = [0.5, 0.7, 1.0, 1.3, 1.5]
    misspec: dict[str, list[dict[str, Any]]] = {"p_high_scale": [], "q_switch_scale": []}
    for scale in scales:
        assumed_ph = replace(
            PERSISTENT_PARAMS, p_high=float(np.clip(PERSISTENT_PARAMS.p_high * scale, 0.01, 0.49))
        )
        m_ph = evaluate_decoder(
            PERSISTENT_PARAMS,
            lambda ap=assumed_ph: _MisspecifiedDecoder(SequentialBPDecoder(fallback="osd0"), ap),
            episodes=episodes,
        )
        m_ph["scale"] = scale
        misspec["p_high_scale"].append(m_ph)

        assumed_q = replace(
            PERSISTENT_PARAMS,
            q_switch=float(np.clip(PERSISTENT_PARAMS.q_switch * scale, 1e-5, 0.5)),
        )
        m_q = evaluate_decoder(
            PERSISTENT_PARAMS,
            lambda ap=assumed_q: _MisspecifiedDecoder(SequentialBPDecoder(fallback="osd0"), ap),
            episodes=episodes,
        )
        m_q["scale"] = scale
        misspec["q_switch_scale"].append(m_q)

    return {
        "contrast_sweep": {
            "p_low": p_low,
            "p_high_values": p_high_values,
            "theoretical_crossover_p_high": crossover_p_high,
            "series": contrast_series,
        },
        "ablations": ablations,
        "misspecification": misspec,
    }


def run_exp5_realtime_latency(episodes: int) -> dict[str, Any]:
    """Experiment 5: Real-time wall-clock decoding latency & missed-deadline tradeoffs."""
    rt_episodes = max(1, min(episodes, 10))
    rt_params = replace(PERSISTENT_PARAMS, horizon=40)
    tick_budgets = [3.0, 6.0, 12.0]

    rt_decoders: list[tuple[str, Callable[[], BaseDecoder] | None]] = [
        ("unattended", None),
        ("oneshot_bp", lambda: BPDecoder(fallback="min_weight")),
        ("seq_bp_osd0", lambda: SequentialBPDecoder(fallback="osd0")),
        ("exact_pomdp", ExactSteanePOMDPDecoder),
        (
            "slow_heavy_decoder_10ms",
            lambda: _SlowDelayDecoder(SequentialBPDecoder(fallback="osd0"), delay_ms=10.0),
        ),
    ]

    realtime_grid: dict[str, list[dict[str, Any]]] = {name: [] for name, _ in rt_decoders}
    for tick_ms in tick_budgets:
        for name, factory in rt_decoders:
            metrics = evaluate_decoder(
                rt_params, factory, episodes=rt_episodes, tick_ms=tick_ms
            )
            metrics["tick_ms"] = tick_ms
            realtime_grid[name].append(metrics)

    # Pure synchronous compute latency per cycle (zero sleep overhead)
    compute_bench: dict[str, float] = {}
    bench_params = replace(PERSISTENT_PARAMS, horizon=200)
    bench_episodes = max(1, min(episodes, 20))
    for name, factory, use_oracle in [
        ("oneshot_bp", lambda: BPDecoder(fallback="min_weight"), False),
        ("seq_bp_osd0", lambda: SequentialBPDecoder(fallback="osd0"), False),
        ("exact_pomdp", ExactSteanePOMDPDecoder, False),
        ("oracle_ml", OracleMLDecoder, True),
    ]:
        res = evaluate_decoder(
            bench_params, factory, episodes=bench_episodes, use_oracle=use_oracle
        )
        compute_bench[name] = res["ms_per_cycle"]

    return {
        "rt_params": rt_params.__dict__,
        "tick_budgets_ms": tick_budgets,
        "realtime_grid": realtime_grid,
        "compute_ms_per_cycle": compute_bench,
    }


def _write_summary_csv(exp1: dict[str, Any], csv_path: Path) -> None:
    fields = [
        "regime",
        "decoder",
        "episodes",
        "mean_lifetime",
        "ci95_lifetime",
        "mean_readout_lifetime",
        "mean_reward",
        "ci95_reward",
        "full_survival_rate",
        "syndrome_clear_rate",
        "fallback_rate",
        "ms_per_cycle",
    ]
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for regime_name, regime_data in exp1.items():
            for dec_name, metrics in regime_data["decoders"].items():
                row = {"regime": regime_name, "decoder": dec_name}
                for key in fields[2:]:
                    row[key] = metrics.get(key)
                writer.writerow(row)


def _print_exp1_table(exp1: dict[str, Any]) -> None:
    for regime_name, regime_data in exp1.items():
        print(f"\n=== Experiment 1 ({regime_name}) ===")
        print(
            f"{'Decoder':20s} | {'Lifetime':>14s} | {'Readout':>8s} | "
            f"{'Reward':>15s} | {'Surv%':>6s} | {'Clear%':>6s} | {'FB%':>6s}"
        )
        print("-" * 92)
        for name, m in regime_data["decoders"].items():
            fb = f"{m['fallback_rate'] * 100:5.1f}%" if m["fallback_rate"] is not None else "   N/A"
            print(
                f"{name:20s} | {m['mean_lifetime']:6.2f} +/- {m['ci95_lifetime']:4.2f} | "
                f"{m['mean_readout_lifetime']:8.2f} | "
                f"{m['mean_reward']:7.2f} +/- {m['ci95_reward']:4.2f} | "
                f"{m['full_survival_rate'] * 100:5.1f}% | "
                f"{m['syndrome_clear_rate'] * 100:5.1f}% | {fb}"
            )


def run_selected_experiments(
    *,
    episodes: int,
    out_dir: Path,
    selected: Sequence[str],
) -> dict[str, Any]:
    """Runs the selected experiments and persists JSON/CSV artifacts to `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    runners: dict[str, Callable[[int], dict[str, Any]]] = {
        "exp1": run_exp1_canonical,
        "exp2": run_exp2_belief_tracking,
        "exp3": run_exp3_q_sweep,
        "exp4": run_exp4_contrast_ablations_misspec,
        "exp5": run_exp5_realtime_latency,
    }
    outputs: dict[str, Any] = {}
    for key in selected:
        t0 = time.perf_counter()
        print(f"Running {key} (episodes={episodes})...", flush=True)
        data = runners[key](episodes)
        outputs[key] = data
        json_path = out_dir / f"{key}.json"
        json_path.write_text(json.dumps(data, indent=2))
        if key == "exp1":
            _write_summary_csv(data, out_dir / "summary_table.csv")
            _print_exp1_table(data)
        print(f"Saved {json_path} in {time.perf_counter() - t0:.1f}s", flush=True)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run AA228/CS238 Steane Quantum BP experiments (Exp 1-5)."
    )
    parser.add_argument(
        "--episodes", type=int, default=300, help="Paired Monte Carlo episodes per setting."
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Fast smoke-test run (overrides --episodes to 30).",
    )
    parser.add_argument(
        "--out", type=Path, default=Path("results"), help="Output directory for JSON/CSV files."
    )
    parser.add_argument(
        "--only",
        nargs="+",
        choices=("exp1", "exp2", "exp3", "exp4", "exp5"),
        default=["exp1", "exp2", "exp3", "exp4", "exp5"],
        help="Subset of experiments to execute.",
    )
    args = parser.parse_args()
    episodes = 30 if args.quick else args.episodes
    run_selected_experiments(episodes=episodes, out_dir=args.out, selected=args.only)


if __name__ == "__main__":
    main()
