#!/usr/bin/env python3
"""Generate the performance overview figure for the ACT StarryOS README.

Three horizontal bar panels (latency / memory / model size), log x-axis so the
QEMU TCG entry and the RK3588 entries stay readable on one scale.
StarryOS rows use the primary color; Linux/Ubuntu control rows use a lighter
tone, so the "target OS vs control" distinction is visible at a glance.

All numbers below are transcribed from README.md and docs/metrics.md; this
script only renders them, it does not re-measure. Labels are in English so the
figure renders identically on any platform (no CJK font dependency).

Requires matplotlib (host generation only; not needed on boards).
Output: docs/figures/fig_perf_overview.png (220 dpi).

Usage:
    python3 tools/make_perf_overview.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
except ImportError as exc:  # pragma: no cover
    raise SystemExit(f"需要 matplotlib 生成图表: {exc}")

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "docs" / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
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

C_STARRY = "#2b6cb0"
C_LINUX = "#a0aec0"
C_MIXED = "#2c7a7b"
C_NA = "#e2e8f0"
C_TEXT = "#2d3748"

# label, is_target_os, latency_ms, memory_mib, model_mib, latency_text, memory_text, model_text
ROWS = [
    ("SG2002 StarryOS (TPU BF16)", True, 90.691, None, 96.0,
     "90.691 ms", "n/a", "96 MB"),
    ("SG2002 Linux (TPU BF16)", False, 86.342, 14.288, 96.0,
     "86.342 ms", "14.3 MiB", "96 MB"),
    ("RK3588 StarryOS (RKNN fp16)", True, 51.6, None, 97.15,
     "51.6 ms", "n/a", "97.15 MiB"),
    ("RK3588 Ubuntu (RKNN fp16)", False, 22.5, 110.2, 97.15,
     "22.5 ms", "110.2 MiB", "97.15 MiB"),
    ("RK3588 Ubuntu (mixed cand.)", False, 17.265, 107.4, 91.37,
     "17.265 ms", "107.4 MiB", "91.37 MiB"),
    ("RK3588 Ubuntu (ORT CPU)", False, 72.0, 294.0, 193.26,
     "72 ms", "294 MiB", "193.26 MiB"),
    ("QEMU StarryOS (ORT CPU, TCG)", True, 17055.3, 329.3, 193.26,
     "~17.0 s", "329.3 MiB", "193.26 MiB"),
]


def _panel(ax, rows, key, title, xlabel, fmt):
    labels = [r[0] for r in rows]
    vals = [r[key] for r in rows]
    colors = []
    for r in rows:
        if r[key] is None:
            colors.append(C_NA)
        elif r[4] == 91.37:
            colors.append(C_MIXED)
        else:
            colors.append(C_STARRY if r[1] else C_LINUX)

    y = list(range(len(rows)))
    bars = ax.barh(y, [v if v is not None else 0 for v in vals],
                   color=colors, edgecolor="#4a5568", linewidth=0.5, height=0.62)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xscale("log")
    ax.set_title(title, pad=8)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", linestyle="--", alpha=0.75)
    ax.set_axisbelow(True)
    ax.invert_yaxis()

    for bar, r in zip(bars, rows):
        v = r[key]
        if v is None:
            ax.annotate("not collected", xy=(1.0, bar.get_y() + bar.get_height() / 2),
                        xycoords=("axes fraction", "data"), xytext=(6, 0),
                        textcoords="offset points", va="center", ha="left",
                        fontsize=8.2, color="#718096", style="italic")
            continue
        ax.text(v * 1.12, bar.get_y() + bar.get_height() / 2, fmt(r),
                va="center", ha="left", fontsize=8.8, color=C_TEXT)

    present = [v for v in vals if v is not None]
    maxv = max(present)
    minv = min(present)
    ax.set_xlim(left=minv * 0.45, right=maxv * 14)


def main() -> None:
    ap = argparse.ArgumentParser(description="生成性能总览图")
    ap.add_argument("--out", default=str(FIG_DIR / "fig_perf_overview.png"))
    args = ap.parse_args()

    FIG_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2))
    _panel(axes[0], ROWS, 2, "(a) Inference latency", "milliseconds (log scale)", lambda r: r[5])
    _panel(axes[1], ROWS, 3, "(b) Runtime memory", "MiB (log scale)", lambda r: r[6])
    _panel(axes[2], ROWS, 4, "(c) Model size", "MiB (log scale)", lambda r: r[7])

    handles = [
        Patch(facecolor=C_STARRY, edgecolor="#4a5568", label="Target OS (StarryOS)"),
        Patch(facecolor=C_LINUX, edgecolor="#4a5568", label="Control env (Linux / Ubuntu)"),
        Patch(facecolor=C_MIXED, edgecolor="#4a5568", label="Experimental candidate (not submitted)"),
        Patch(facecolor=C_NA, edgecolor="#4a5568", label="not collected"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.012), fontsize=9.5)

    fig.suptitle("Inference performance and resource usage across three platforms",
                 fontsize=13, y=0.985, color=C_TEXT)
    fig.text(0.5, 0.115,
             "QEMU is pure software emulation (TCG): 17 s does not reflect model performance.  "
             "On SG2002, StarryOS and Linux produce byte-identical output over the full "
             "666-frame regression (90.691 / 86.342 ms per frame).",
             ha="center", fontsize=9, color="#4a5568")

    fig.tight_layout(rect=(0, 0.145, 1, 0.955))
    out = Path(args.out)
    fig.savefig(out, dpi=220, bbox_inches="tight", facecolor="white")
    print(f"已生成 {out}")


if __name__ == "__main__":
    main()
