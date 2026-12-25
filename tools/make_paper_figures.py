#!/usr/bin/env python3
"""Generate paper-style metrics figures for the ACT StarryOS report.

Requires matplotlib + numpy (host generation only; not needed on boards).
Figures are written to docs/figures/ as 220-dpi PNG files.

Usage:
    python3 tools/make_paper_figures.py
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
except ImportError as exc:  # pragma: no cover
    raise SystemExit(f"需要 matplotlib 生成图表: {exc}")

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "docs" / "figures"
DATA_CSV = FIG_DIR / "data" / "sg2002_666_frames.csv"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9.5,
    "axes.edgecolor": "#4a5568",
    "axes.linewidth": 0.8,
    "grid.color": "#d9dee7",
    "grid.linewidth": 0.6,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

C_BLUE = "#2b6cb0"
C_LBLUE = "#63b3ed"
C_TEAL = "#2c7a7b"
C_GREEN = "#2f855a"
C_ORANGE = "#dd6b20"
C_GRAY = "#718096"
C_RED = "#c53030"
C_GOLD = "#d69e2e"


def save(fig, name: str) -> Path:
    path = FIG_DIR / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path} ({path.stat().st_size} bytes)")
    return path


def fig_accuracy_666():
    # (label, errors, accuracy, color)
    rows = [
        ("RK3588 Ubuntu · RKNN mixed INT8 (libjpeg)", 0, 100.00, C_GREEN),
        ("RK3588 Ubuntu · RKNN fp16 (libjpeg)", 1, 99.85, C_BLUE),
        ("RK3588 Ubuntu · RKNN fp16 (stb_image)", 8, 98.80, C_LBLUE),
        ("RK3588 Ubuntu · ORT fp32 (stb_image)", 8, 98.80, C_GRAY),
        ("SG2002 Linux · TPU BF16 (host PIL)", 24, 96.40, C_ORANGE),
        ("SG2002 StarryOS · TPU BF16 (host PIL)", 24, 96.40, C_GOLD),
    ]
    # barh draws bottom-to-top; reverse so first row is on top
    rows = rows[::-1]
    labels = [r[0] for r in rows]
    errs = [r[1] for r in rows]
    accs = [r[2] for r in rows]
    colors = [r[3] for r in rows]

    fig, ax = plt.subplots(figsize=(9.0, 3.6))
    y = np.arange(len(rows))
    bars = ax.barh(y, errs, color=colors, height=0.62, edgecolor="white", linewidth=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 28)
    ax.set_xlabel("Direction mismatches out of 666 frames (lower is better)")
    ax.set_title("666-frame direction accuracy by backend and preprocessing")
    ax.grid(axis="x", linestyle="--", alpha=0.75, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for i, ((bar, err, acc)) in enumerate(zip(bars, errs, accs)):
        ax.text(max(err + 0.35, 0.35), bar.get_y() + bar.get_height() / 2,
                f"{err} errors · {acc:.2f}%", va="center", ha="left", fontsize=9.2,
                color="#1a202c")
    fig.text(0.01, -0.03,
             "RK3588: Ubuntu control (board JPEG decode); SG2002: Buildroot/StarryOS with host PIL input. "
             "Mixed candidate is experimental (not submitted model).",
             fontsize=7.8, color="#4a5568")
    return save(fig, "fig_accuracy_666.png")


def load_sg2002_csv():
    ref_d, cand_d, errors = [], [], []
    with DATA_CSV.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ref_d.append(float(row["ref_left_minus_right"]))
            cand_d.append(float(row["cand_left_minus_right"]))
            errors.append(int(row["error"]))
    return np.asarray(ref_d), np.asarray(cand_d), np.asarray(errors, dtype=bool)


def fig_sg2002_error_analysis():
    ref_d, cand_d, errors = load_sg2002_csv()
    delta = cand_d - ref_d
    critical = np.abs(ref_d) < 5e-4
    crit_err = int((errors & critical).sum())
    crit_total = int(critical.sum())
    non_err = int((errors & ~critical).sum())
    non_total = int((~critical).sum())

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.1),
                             gridspec_kw={"width_ratios": [1.35, 1.0, 1.1]})

    # (a) scatter candidate vs reference
    ax = axes[0]
    lim = max(np.abs(ref_d).max(), np.abs(cand_d).max()) * 1.08
    ax.axvspan(-5e-4, 5e-4, color="#f6ad55", alpha=0.16, label="|ref L-R| < 5e-4")
    ax.plot([-lim, lim], [-lim, lim], color="#4a5568", linestyle="--", linewidth=1.0,
            label="y = x")
    ax.axhline(0, color="#cbd5e0", linewidth=0.6, zorder=0)
    ax.axvline(0, color="#cbd5e0", linewidth=0.6, zorder=0)
    ax.scatter(ref_d[~errors], cand_d[~errors], s=10, color=C_TEAL, alpha=0.38,
               linewidths=0, label="Correct (642)")
    ax.scatter(ref_d[errors], cand_d[errors], s=30, color=C_RED, alpha=0.95,
               edgecolors="white", linewidths=0.4, zorder=5,
               label="Direction error (24)")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("Reference first-step L-R")
    ax.set_ylabel("Candidate first-step L-R")
    ax.set_title("(a) Candidate vs. reference first-step L-R")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.92)
    ax.text(0.98, 0.04, "24 / 666 errors", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=9, color=C_RED,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#feb2b2"))

    # (b) error rate by reference margin
    ax = axes[1]
    groups = ["|ref L-R| < 5e-4\n(critical band)", "|ref L-R| >= 5e-4\n(non-critical)"]
    rates = [100.0 * crit_err / crit_total, 100.0 * non_err / non_total]
    counts = [f"{crit_err} / {crit_total}", f"{non_err} / {non_total}"]
    bars = ax.bar([0, 1], rates, color=[C_ORANGE, C_GRAY], width=0.56,
                  edgecolor="white", linewidth=0.7)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(groups, fontsize=8.6)
    ax.set_ylim(0, max(rates) * 1.32)
    ax.set_ylabel("Direction error rate (%)")
    ax.set_title("(b) Error rate by reference margin")
    ax.grid(axis="y", linestyle="--", alpha=0.55)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bar, rate, count in zip(bars, rates, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.9,
                f"{rate:.1f}%\n({count})", ha="center", va="bottom", fontsize=8.6)

    # (c) distribution of delta L-R
    ax = axes[2]
    ax.hist(delta * 1e4, bins=36, color=C_LBLUE, edgecolor="white", linewidth=0.4)
    mean = delta.mean()
    ax.axvline(mean * 1e4, color=C_RED, linestyle="--", linewidth=1.4)
    ax.axvline(0.0, color="#4a5568", linestyle=":", linewidth=1.0)
    ax.text(mean * 1e4 + 0.08, ax.get_ylim()[1] * 0.88,
            f"mean = +{mean * 1e4:.2f}×10⁻⁴ L-R\n({mean:+.2e})",
            color=C_RED, fontsize=8.2, va="top")
    ax.set_xlabel("Candidate − reference first-step L-R (×10⁻⁴)")
    ax.set_ylabel("Frames")
    ax.set_title("(c) First-step L-R bias (all 666 frames)")
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=1.5)
    return save(fig, "fig_sg2002_error_analysis.png")


def fig_quantization_ablation():
    # (label, errors, size_text, color)
    rows = [
        ("INT8 all (original ONNX)", 294, "51 MB", C_GRAY),
        ("INT8 all + final LN reparam.", 254, "51 MB", C_GRAY),
        ("INT8 all + 22 LN reparam.", 225, "51 MB", C_GRAY),
        ("Auto-hybrid + 22 LN reparam.", 193, "59 MB", C_LBLUE),
        ("FP16 baseline (submitted)", 1, "97.15 MiB", C_BLUE),
        ("Mixed INT8 backbone.6.1/7.1 + FP16", 0, "91.37 MiB", C_GREEN),
    ]
    rows = rows[::-1]
    labels = [r[0] for r in rows]
    errs = [r[1] for r in rows]
    sizes = [r[2] for r in rows]
    colors = [r[3] for r in rows]

    fig, ax = plt.subplots(figsize=(9.4, 3.8))
    y = np.arange(len(rows))
    bars = ax.barh(y, errs, color=colors, height=0.62, edgecolor="white", linewidth=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 340)
    ax.set_xlabel("Direction mismatches out of 666 frames (lower is better)")
    ax.set_title("RK3588 quantization ablation · fixed PIL input · 666 frames")
    ax.grid(axis="x", linestyle="--", alpha=0.6)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bar, err, size in zip(bars, errs, sizes):
        ax.text(bar.get_width() + 4, bar.get_y() + bar.get_height() / 2,
                f"{err}/666  ·  {size}", va="center", ha="left", fontsize=8.8,
                color="#1a202c")
    fig.text(0.01, -0.03,
             "Lower is better. Mixed candidate is experimental (submission remains FP16). "
             "All rows use fixed PIL input and state=[0,0]; w8a8/auto-hybrid rows are historical calibration artifacts.",
             fontsize=7.6, color="#4a5568")
    return save(fig, "fig_quantization_ablation.png")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["accuracy", "sg2002", "quantization"], default=None)
    args = ap.parse_args()
    if args.only in (None, "accuracy"):
        fig_accuracy_666()
    if args.only in (None, "sg2002"):
        fig_sg2002_error_analysis()
    if args.only in (None, "quantization"):
        fig_quantization_ablation()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
