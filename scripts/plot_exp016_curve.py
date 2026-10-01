"""EXP-016 figures from curve_points.csv (no metric is recomputed here).

fig1_tradeoff_planes.png   three 2-D planes (privacy-utility, privacy-fidelity, fidelity-utility);
                           the three axes are never merged into one score
fig2_filter_class_mia.png  MIA AUC by target class along the DCR-filter axis, with bootstrap CIs
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CURVE = ROOT / "results/curve/default_credit/tabdiff"
# Reference palette of the dataviz skill (light surface); slots 1-3 validate for all pairs.
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
PRIMARY = {"mia_auc": "MIA ROC-AUC  (privacy, 0.5 = no signal)",
           "tstr_pr_auc": "TSTR PR-AUC  (utility, higher is better)",
           "c2st_without_target": "C2ST AUC  (fidelity, 0.5 = indistinguishable)"}


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def plane(ax, data: pd.DataFrame, x: str, y: str, label_offsets: dict) -> None:
    """One 2-D plane: checkpoint axis (seed mean + single seeds) and filter axis."""
    style(ax)
    a = data[(data.axis == "A") & (data.knob != "best")]
    ax.scatter(a[x], a[y], s=14, color=BLUE, alpha=0.35, linewidths=0, zorder=2)
    mean = a.groupby("knob")[[x, y]].mean().loc[["2000", "4000", "6000", "8000"]]
    ax.plot(mean[x], mean[y], color=BLUE, linewidth=2, zorder=3, solid_capstyle="round")
    ax.scatter(mean[x], mean[y], s=64, color=BLUE, edgecolors=SURFACE, linewidths=2, zorder=4,
               label="Training progress (non-EMA checkpoint, mean of 3 sampling seeds)")
    b = data[data.axis == "B"].sort_values("q")
    ax.plot(b[x], b[y], color=ORANGE, linewidth=2, zorder=3, solid_capstyle="round")
    ax.scatter(b[x], b[y], s=64, color=ORANGE, marker="s", edgecolors=SURFACE, linewidths=2, zorder=4,
               label="DCR filter on best-EMA samples (q% closest-to-train rows removed)")
    for knob, (dx, dy) in label_offsets["A"].items():
        ax.annotate(f"ep {knob}", (mean.loc[knob, x], mean.loc[knob, y]), xytext=(dx, dy),
                    textcoords="offset points", fontsize=8.5, color=INK2)
    for q, (dx, dy) in label_offsets["B"].items():
        row = b[b.q == q].iloc[0]
        ax.annotate(f"q={q}", (row[x], row[y]), xytext=(dx, dy), textcoords="offset points", fontsize=8.5, color=INK2)
    ax.set_xlabel(PRIMARY[x], fontsize=9.5, color=INK2)
    ax.set_ylabel(PRIMARY[y], fontsize=9.5, color=INK2)


def figure_planes(data: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), facecolor=SURFACE)
    plane(axes[0], data, "mia_auc", "tstr_pr_auc", {"A": {"2000": (-46, -4), "4000": (8, 2), "8000": (8, -10)},
                                                   "B": {0: (8, -12), 25: (-8, 8), 50: (-8, -14)}})
    axes[0].axvline(0.5, color=AXIS, linewidth=1)
    axes[0].set_title("Privacy vs utility", loc="left", fontsize=11.5, color=INK, pad=10)
    plane(axes[1], data, "mia_auc", "c2st_without_target",
          {"A": {"2000": (8, -3), "8000": (8, 6)}, "B": {0: (-30, -14), 10: (8, -12), 25: (8, -4), 50: (8, -4)}})
    axes[1].axvline(0.5, color=AXIS, linewidth=1)
    axes[1].set_title("Privacy vs fidelity", loc="left", fontsize=11.5, color=INK, pad=10)
    plane(axes[2], data, "c2st_without_target", "tstr_pr_auc", {"A": {"2000": (8, 4), "4000": (8, 2)},
                                                               "B": {0: (-30, -14), 25: (-8, 8), 50: (-34, -14)}})
    axes[2].set_title("Fidelity vs utility", loc="left", fontsize=11.5, color=INK, pad=10)
    trtr = data["trtr_pr_auc"].iloc[0]
    for ax in (axes[0], axes[2]):
        ax.set_ylim(0.530, 0.566)
        ax.axhline(trtr, color=AXIS, linewidth=1)
        ax.annotate(f"TRTR (real train) {trtr:.3f}", (ax.get_xlim()[1], trtr), xytext=(-4, 4),
                    textcoords="offset points", ha="right", fontsize=8.5, color=MUTED)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=9.5, labelcolor=INK2)
    fig.suptitle("UCI Default + TabDiff: fidelity, utility and privacy along two knobs (small dots = single sampling seeds)",
                 x=0.012, ha="left", fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def figure_class_mia(data: pd.DataFrame, out: Path) -> None:
    b = data[data.axis == "B"].sort_values("q").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8.6, 5.2), facecolor=SURFACE)
    style(ax)
    ax.axhline(0.5, color=AXIS, linewidth=1)
    series = [("Default (target = 1)", "mia_auc_default", "mia_default_ci_low", "mia_default_ci_high", ORANGE, "o", -0.18),
              ("All records", "mia_auc", "mia_ci_low", "mia_ci_high", BLUE, "s", 0.0),
              ("Non-default (target = 0)", "mia_auc_nondefault", "mia_nondefault_ci_low", "mia_nondefault_ci_high", AQUA, "D", 0.18)]
    positions = range(len(b))
    for name, value, low, high, color, marker, shift in series:
        xs = [p + shift for p in positions]
        ax.vlines(xs, b[low], b[high], color=color, linewidth=2, alpha=0.45, zorder=2)
        ax.plot(xs, b[value], color=color, linewidth=2, zorder=3)
        ax.scatter(xs, b[value], s=64, color=color, marker=marker, edgecolors=SURFACE, linewidths=2, zorder=4, label=name)
        ax.annotate(f"{b[value].iloc[-1]:.3f}", (xs[-1], b[value].iloc[-1]), xytext=(9, -3),
                    textcoords="offset points", fontsize=9, color=INK2)
    ax.set_xticks(list(positions), [f"{int(q)}%" for q in b.q])
    ax.set_xlim(-0.5, len(b) - 0.25)
    ax.set_xlabel("Synthetic rows removed by the DCR filter (closest to Real Train first)", fontsize=9.5, color=INK2)
    ax.set_ylabel("MIA ROC-AUC (0.5 = no member signal)", fontsize=9.5, color=INK2)
    ax.set_title("The filter removes the member signal for non-defaulters, not for defaulters\n"
                 "bars = bootstrap 95% CI; non-member control = reused External Test",
                 loc="left", fontsize=11, color=INK, pad=10)
    ax.legend(frameon=False, fontsize=9.5, labelcolor=INK2, loc="upper right")
    fig.tight_layout()
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--curve-dir", type=Path, default=CURVE)
    args = parser.parse_args()
    data = pd.read_csv(args.curve_dir / "curve_points.csv", dtype={"knob": str})
    data["q"] = pd.to_numeric(data["knob"].where(data.axis == "B"), errors="coerce")
    out = args.curve_dir / "plots"
    out.mkdir(exist_ok=True)
    figure_planes(data, out / "fig1_tradeoff_planes.png")
    figure_class_mia(data, out / "fig2_filter_class_mia.png")
    print(f"figures -> {out}")


if __name__ == "__main__":
    main()
