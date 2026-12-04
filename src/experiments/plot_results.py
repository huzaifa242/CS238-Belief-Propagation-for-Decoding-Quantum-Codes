"""Publication-ready matplotlib plotting for Experiments 1-5 (AA228/CS238 paper).

Reads JSON outputs written by `src.experiments.run_benchmarks` and generates
PDF/PNG figures formatted cleanly for the JMLR/AA228 single-column template.

Usage:
    python3 -m src.experiments.plot_results --in results --out figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

# Colorblind-safe Okabe-Ito palette and consistent display labels across all plots.
DECODER_STYLE: dict[str, tuple[str, str, str]] = {
    "raw_bp": ("Raw BP (no fallback)", "#999999", ":"),
    "oneshot_bp": ("One-Shot BP + Min-Weight", "#E69F00", "--"),
    "seq_bp_min_weight": ("Sequential BP + Min-Weight", "#56B4E9", "-."),
    "seq_bp_osd0": ("Sequential BP + OSD-0", "#0072B2", "-"),
    "exact_pomdp": ("Exact 128-State POMDP", "#009E73", "--"),
    "oracle_ml": ("Oracle ML (upper bound)", "#000000", "-"),
}


def _import_plt() -> Any:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit(
            "matplotlib is required to render figures. Install via: pip install -e '.[dev]'"
        ) from exc
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 150,
            "savefig.dpi": 300,
        }
    )
    return plt


def _save(fig: Any, out_dir: Path, stem: str, formats: list[str]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        fig.savefig(out_dir / f"{stem}.{fmt}", bbox_inches="tight")


def plot_exp1_survival(data: dict[str, Any], out_dir: Path, formats: list[str]) -> None:
    """Figure 1: Logical survival probability P(ell_t = 0) vs. cycle t."""
    plt = _import_plt()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)
    titles = {
        "moderate_persistence": "Moderate Persistence (q = 0.01, p_high = 0.15)",
        "strong_persistence": "Strong Persistence (q = 0.002, p_high = 0.25)",
    }

    for ax, (regime_key, title) in zip(axes, titles.items(), strict=True):
        decoders = data[regime_key]["decoders"]
        for name in (
            "raw_bp",
            "oneshot_bp",
            "seq_bp_min_weight",
            "seq_bp_osd0",
            "exact_pomdp",
            "oracle_ml",
        ):
            if name not in decoders:
                continue
            label, color, style = DECODER_STYLE[name]
            # Use readout_survival_curve for raw_bp so uncleared errors are reflected honestly.
            curve_key = "readout_survival_curve" if name == "raw_bp" else "survival_curve"
            curve = np.asarray(decoders[name][curve_key], dtype=float)
            cycles = np.arange(1, len(curve) + 1)
            lw = 2.2 if name in ("seq_bp_osd0", "oracle_ml") else 1.6
            ax.plot(cycles, curve, label=label, color=color, linestyle=style, linewidth=lw)
        ax.set_title(title)
        ax.set_xlabel("Protection Cycle (t)")
        ax.set_ylim(-0.02, 1.03)
        ax.grid(alpha=0.25)

    axes[0].set_ylabel("Logical Survival Probability")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.14))
    fig.tight_layout()
    _save(fig, out_dir, "fig1_survival_curves", formats)
    plt.close(fig)


def plot_exp2_belief_tracking(data: dict[str, Any], out_dir: Path, formats: list[str]) -> None:
    """Figure 2: 7-qubit regime belief trajectories vs. ground-truth hidden regimes."""
    plt = _import_plt()
    traj = data["trajectory"]
    theta = np.asarray(traj["true_theta"], dtype=float)  # (T, 7)
    seq_b = np.asarray(traj["seq_bp_belief"], dtype=float)
    pomdp_b = np.asarray(traj["exact_pomdp_belief"], dtype=float)
    cycles = np.arange(1, len(theta) + 1)

    fig, axes = plt.subplots(7, 1, figsize=(8.5, 7.2), sharex=True, sharey=True)
    for q_idx, ax in enumerate(axes):
        ax.fill_between(
            cycles,
            0.0,
            1.0,
            where=theta[:, q_idx] > 0.5,
            color="#D55E00",
            alpha=0.18,
            label="True High Regime" if q_idx == 0 else None,
        )
        ax.plot(
            cycles,
            pomdp_b[:, q_idx],
            color="#009E73",
            linestyle="--",
            linewidth=1.3,
            label="Exact 128-State POMDP" if q_idx == 0 else None,
        )
        ax.plot(
            cycles,
            seq_b[:, q_idx],
            color="#0072B2",
            linewidth=1.5,
            label="Sequential BP Belief b_{t,i}" if q_idx == 0 else None,
        )
        ax.set_ylabel(f"Q{q_idx + 1}", rotation=0, labelpad=14, va="center")
        ax.set_yticks([0.0, 0.5, 1.0])
        ax.set_ylim(-0.05, 1.05)
        ax.grid(alpha=0.2)

    axes[0].set_title("Per-Qubit Hidden Regime Tracking from 3-Bit Syndromes")
    axes[-1].set_xlabel("Protection Cycle (t)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout()
    _save(fig, out_dir, "fig2_belief_tracking", formats)
    plt.close(fig)


def plot_exp3_q_sweep(data: dict[str, Any], out_dir: Path, formats: list[str]) -> None:
    """Figure 3: Mean logical lifetime vs. regime switching rate q_switch (log scale)."""
    plt = _import_plt()
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    for name in ("oneshot_bp", "seq_bp_min_weight", "seq_bp_osd0", "exact_pomdp", "oracle_ml"):
        if name not in data["series"]:
            continue
        series = data["series"][name]
        qs = [pt["q_switch"] for pt in series]
        means = [pt["mean_lifetime"] for pt in series]
        cis = [pt["ci95_lifetime"] for pt in series]
        label, color, style = DECODER_STYLE[name]
        ax.errorbar(
            qs,
            means,
            yerr=cis,
            label=label,
            color=color,
            linestyle=style,
            marker="o",
            markersize=4.5,
            capsize=2.5,
            linewidth=1.8,
        )

    ax.set_xscale("log")
    ax.set_xlabel("Regime Switching Probability (q_switch, log scale)")
    ax.set_ylabel("Mean Logical Lifetime (cycles)")
    ax.set_title("Effect of Regime Persistence on Decoding Performance")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    _save(fig, out_dir, "fig3_q_sweep", formats)
    plt.close(fig)


def plot_exp4_contrast_ablations(data: dict[str, Any], out_dir: Path, formats: list[str]) -> None:
    """Figure 4: (a) p_high contrast sweep, (b) BP/fallback ablations, (c) misspecification."""
    plt = _import_plt()
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))

    # Panel A: p_high contrast sweep
    ax_a = axes[0]
    cs = data["contrast_sweep"]
    for name in ("oneshot_bp", "seq_bp_osd0", "exact_pomdp", "oracle_ml"):
        series = cs["series"][name]
        xs = [pt["p_high"] for pt in series]
        ys = [pt["mean_lifetime"] for pt in series]
        cis = [pt["ci95_lifetime"] for pt in series]
        label, color, style = DECODER_STYLE[name]
        ax_a.errorbar(
            xs, ys, yerr=cis, label=label, color=color, linestyle=style, marker="o", capsize=2.0
        )
    ax_a.axvline(
        cs["theoretical_crossover_p_high"],
        color="#CC79A7",
        linestyle=":",
        linewidth=1.6,
        label="Pair > Single Threshold",
    )
    ax_a.set_xlabel("High-Regime Flip Probability (p_high)")
    ax_a.set_ylabel("Mean Logical Lifetime (cycles)")
    ax_a.set_title("(a) Noise Contrast Sweep")
    ax_a.grid(alpha=0.25)
    ax_a.legend(fontsize=7.5, loc="best")

    # Panel B: BP/Fallback ablations
    ax_b = axes[1]
    ab = data["ablations"]
    ab_order = [
        ("oneshot_raw", "One-Shot Raw"),
        ("oneshot_min_weight", "One-Shot + MW"),
        ("seq_raw", "Seq BP Raw"),
        ("seq_min_weight", "Seq BP + MW"),
        ("seq_osd0_stop_early", "Seq + OSD (early)"),
        ("seq_osd0_iter2", "Seq + OSD (I=2)"),
        ("seq_osd0_iter5", "Seq + OSD (I=5)"),
        ("seq_osd0_iter10", "Seq + OSD (I=10)"),
        ("seq_osd0_iter20", "Seq + OSD (I=20)"),
    ]
    labels = [lbl for key, lbl in ab_order if key in ab]
    vals = [
        ab[key]["mean_readout_lifetime"] if "raw" in key else ab[key]["mean_lifetime"]
        for key, _ in ab_order
        if key in ab
    ]
    errs = [
        ab[key]["ci95_readout_lifetime"] if "raw" in key else ab[key]["ci95_lifetime"]
        for key, _ in ab_order
        if key in ab
    ]
    y_pos = np.arange(len(labels))
    ax_b.barh(y_pos, vals, xerr=errs, color="#0072B2", alpha=0.85, capsize=2.0)
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(labels)
    ax_b.set_xlabel("Mean Lifetime (cycles)")
    ax_b.set_title("(b) BP & Fallback Ablation")
    ax_b.grid(axis="x", alpha=0.25)

    # Panel C: Parameter misspecification
    ax_c = axes[2]
    ms = data["misspecification"]
    for key, lbl, color in [
        ("p_high_scale", r"Misspecified $p_{\mathrm{high}}$", "#0072B2"),
        ("q_switch_scale", r"Misspecified $q$", "#D55E00"),
    ]:
        pts = ms[key]
        xs = [pt["scale"] for pt in pts]
        ys = [pt["mean_lifetime"] for pt in pts]
        cis = [pt["ci95_lifetime"] for pt in pts]
        ax_c.errorbar(xs, ys, yerr=cis, label=lbl, color=color, marker="s", capsize=2.5)
    ax_c.axvline(1.0, color="#666666", linestyle="--", linewidth=1.2)
    ax_c.set_xlabel("Assumed / True Parameter Ratio")
    ax_c.set_ylabel("Mean Logical Lifetime (cycles)")
    ax_c.set_title("(c) Parameter Misspecification")
    ax_c.grid(alpha=0.25)
    ax_c.legend(
        fontsize=8,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=2,
        frameon=True,
    )
    fig.tight_layout()
    _save(fig, out_dir, "fig4_contrast_and_ablations", formats)
    plt.close(fig)


def plot_exp5_realtime_latency(data: dict[str, Any], out_dir: Path, formats: list[str]) -> None:
    """Figure 5: Per-cycle compute latency and real-time missed-deadline degradation."""
    plt = _import_plt()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.9))

    # Panel A: Synchronous ms/cycle compute cost
    ax_a = axes[0]
    comp = data["compute_ms_per_cycle"]
    display_names = {
        "oneshot_bp": "One-Shot BP",
        "seq_bp_osd0": "Sequential BP + OSD-0",
        "exact_pomdp": "Exact 128-State POMDP",
        "oracle_ml": "Oracle ML",
    }
    keys = list(comp.keys())
    x_pos = np.arange(len(keys))
    labels = [display_names.get(k, k) for k in keys]
    vals = [comp[k] for k in keys]
    ax_a.bar(x_pos, vals, color=["#E69F00", "#0072B2", "#009E73", "#000000"][: len(keys)])
    ax_a.set_xticks(x_pos)
    ax_a.set_xticklabels(labels, rotation=18, ha="right")
    ax_a.set_ylabel("Compute Time (ms / cycle)")
    ax_a.set_title("(a) Per-Cycle Decoder Runtime (n = 7)")
    ax_a.grid(axis="y", alpha=0.25)

    # Panel B: Real-time readout lifetime vs. hardware clock tick_ms
    ax_b = axes[1]
    rt_styles = {
        "unattended": ("Unattended (no decoder)", "#999999", ":"),
        "oneshot_bp": ("One-Shot BP", "#E69F00", "--"),
        "seq_bp_osd0": ("Sequential BP + OSD-0", "#0072B2", "-"),
        "exact_pomdp": ("Exact 128-State POMDP", "#009E73", "--"),
        "slow_heavy_decoder_10ms": ("Compute-Heavy Decoder (10 ms)", "#D55E00", "-."),
    }
    for name, (label, color, style) in rt_styles.items():
        if name not in data["realtime_grid"]:
            continue
        pts = data["realtime_grid"][name]
        xs = [pt["tick_ms"] for pt in pts]
        ys = [pt["mean_readout_lifetime"] for pt in pts]
        ax_b.plot(xs, ys, label=label, color=color, linestyle=style, marker="o", linewidth=1.8)
    ax_b.set_xlabel("Hardware Clock Tick Budget (ms)")
    ax_b.set_ylabel("Mean Readout Lifetime (cycles)")
    ax_b.set_title("(b) Real-Time Clock Survival vs. Latency")
    ax_b.grid(alpha=0.25)
    ax_b.legend(
        fontsize=8,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        frameon=True,
    )

    fig.tight_layout()
    _save(fig, out_dir, "fig5_realtime_latency", formats)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render AA228 figures from benchmark JSONs.")
    parser.add_argument("--in", dest="in_dir", type=Path, default=Path("results"))
    parser.add_argument("--out", dest="out_dir", type=Path, default=Path("figures"))
    parser.add_argument("--format", nargs="+", default=["pdf", "png"])
    args = parser.parse_args()

    plotters = [
        ("exp1.json", plot_exp1_survival),
        ("exp2.json", plot_exp2_belief_tracking),
        ("exp3.json", plot_exp3_q_sweep),
        ("exp4.json", plot_exp4_contrast_ablations),
        ("exp5.json", plot_exp5_realtime_latency),
    ]
    for fname, fn in plotters:
        path = args.in_dir / fname
        if path.exists():
            fn(json.loads(path.read_text()), args.out_dir, args.format)
            print(f"Plotted {fname} -> {args.out_dir}")
        else:
            print(f"Skipping {fname} (not found in {args.in_dir})")


if __name__ == "__main__":
    main()
