"""Rebuild the two-panel writing sketch from archived measurements only."""
import csv
from pathlib import Path
from statistics import median

import matplotlib as mpl
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[2] / "experiments/results/utility"
INK, MUTED, GRID = "#152d43", "#4c6479", "#d9e1ea"
TEAL, ORANGE, BLUE = "#006f64", "#ae450f", "#34589f"


def records(name):
    with (DATA / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def draw_errors(ax):
    # Maximum over the two projections for each error, before display scaling.
    sample = {r["arm"]: r for r in records("ablation/rounds.csv")
              if r["seed"] == "33201" and r["round"] == "1"}
    limit = 1_000 / 500
    ax.set(xlim=(1.1, 2.5), ylim=(1.1, 2.5),
           xticks=[1.2, 1.6, 2, 2.4], yticks=[1.2, 1.6, 2, 2.4],
           xlabel="Max. parameter error  (×10⁻³)", ylabel="Max. activation error  (×10⁻³)")
    ax.fill_between([1.1, limit], 1.1, limit, color="#dcf1ea", zorder=-2)
    ax.text(1.16, 1.19, "Both bounds met", color=TEAL, weight="bold", fontsize=9)
    ax.axvline(limit, color=MUTED, ls="--", lw=1)
    ax.axhline(limit, color=MUTED, ls="--", lw=1)
    for arm, label, xy, color, marker in [
        ("param", "Parameter-first", (1.34, 2.28), ORANGE, "^"),
        ("act", "Activation-first", (2.04, 1.47), BLUE, "s"),
        ("dual", "Joint", (1.63, 1.83), TEAL, "o"),
    ]:
        x, y = (float(sample[arm]["max_" + k]) * 1_000 for k in ("p", "a"))
        ax.scatter(x, y, color=color, marker=marker, s=70, zorder=3)
        ax.text(*xy, label, va="center", color=color, fontsize=9.2, weight="bold")


def draw_times(ax):
    ns = (2, 4, 10, 11, 16)
    ax.set(xlim=(-.5, 4.5), ylim=(.6, 1.51), xticks=range(len(ns)), xticklabels=ns,
           yticks=[.6, .8, 1, 1.2, 1.4], xlabel="Clients", ylabel="Proving time  (Gram / Dense)")
    ax.axhspan(.95, 1.05, color="#eef0f3", zorder=-2)
    ax.axhline(1, color=MUTED, ls="--", lw=1)
    for i, n in enumerate(ns):
        rows = records(f"boundary/paired-64-8-{n}.csv")
        times = {(r["mode"], int(r["trial"])): float(r["prove_ms"])
                 for r in rows if int(r["trial"]) != 0}
        if len(rows) != 10 or len(times) != 8:
            raise ValueError(f"Expected one warm-up and four paired trials for n={n}")
        d, g = ([times[m, t] for t in range(1, 5)] for m in ("dense", "shared"))
        rho = median(g) / median(d)
        color = TEAL if rho < .95 else ORANGE if rho > 1.05 else INK
        ax.scatter([i - .19] * 4, [b / a for a, b in zip(d, g)],
                   edgecolors=MUTED, facecolors="none", s=30, lw=1.2, zorder=3,
                   label="Individual pairs" if i == 0 else None)
        ax.scatter(i + .15, rho, color=color, marker="D", s=42, zorder=4,
                   label="Ratio of medians" if i == 0 else None)
        ax.text(i + .15, rho + (-.10 if n == 4 else .06), f"{rho:.3f}", color=color,
                ha="center", va="bottom", weight="bold", fontsize=9)
    ax.legend(loc="upper left", fontsize=9, frameon=False, handletextpad=.3)


def main():
    with mpl.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                         "axes.labelcolor": INK, "axes.edgecolor": GRID,
                         "xtick.color": MUTED, "ytick.color": MUTED,
                         "svg.fonttype": "none", "svg.hashsalt": "zkFedLoRA-writing"}):
        fig, (left, right) = plt.subplots(1, 2, figsize=(10.8, 4.25))
        fig.subplots_adjust(left=.078, right=.977, bottom=.17, top=.79, wspace=.25)
        for ax, title, subtitle in [
            (left, "(a)  Which adapter passes?", "TinyStories-1M  /  seed 33201  /  round 1  /  rank 8"),
            (right, "(b)  Which proof costs less?", "Synthetic inputs  /  width 64  /  rank 8  /  4 pairs each"),
        ]:
            ax.spines[["right", "top"]].set_visible(False)
            ax.tick_params(length=0, pad=6)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color=GRID, lw=.6)
            ax.text(0, 1.18, title, transform=ax.transAxes, weight="bold", fontsize=13)
            ax.text(0, 1.07, subtitle, transform=ax.transAxes, color=MUTED, fontsize=9.5)
        draw_errors(left)
        draw_times(right)
        svg = HERE / "motivation.svg"
        fig.savefig(svg, metadata={"Date": None})
        lines = svg.read_text(encoding="utf-8").splitlines()
        svg.write_text("".join(line.rstrip() + "\n" for line in lines), encoding="utf-8")
        plt.close(fig)


if __name__ == "__main__":
    main()
