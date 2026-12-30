"""Figure 2. Main grid and an independent view of within-shape variability."""
from math import isclose, isfinite
from statistics import median

import matplotlib as mpl
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from journal import BAND, BLUE, INK, MUTED, ORANGE, STYLE, export, panels, records

WIDTHS, RANKS, CLIENTS = (64, 128, 256), (2, 4, 8), (2, 4, 8, 16)
PROBES = (2, 4, 10, 11, 16)
COLORS = ("#236B95", "#B9DCEA", BAND, "#F2A473")
KEYS = ("ρ ≤ 0.50", "0.50 < ρ < 0.95", "0.95 ≤ ρ ≤ 1.05", "ρ > 1.05")


def shape(row):
    return tuple(int(row[k]) for k in ("width", "rank", "clients"))


def cells(measured):
    grid = records("boundary/grid.csv")
    expected = {(d, r, n) for d in WIDTHS for r in RANKS for n in CLIENTS}
    if len(grid) != len(expected) or {shape(r) for r in grid} != expected:
        raise ValueError("Check the dimensions and uniqueness of the grid")
    # Pending and cross-host runs carry no performance ratio.
    table = {shape(r): (None, "No Dense") for r in grid if r["timing"] == "pending"}
    for row in measured:
        if row["grid"] != "1":
            continue
        key = shape(row)
        if row["band"] == "cross_host":
            table.setdefault(key, (None, "Cross-host"))
            continue
        if key in table and table[key][1] != "Cross-host":
            raise ValueError(f"Review duplicate measurements or stale grid for {key}")
        source = row["source"]
        mark = ("A" if source.startswith("paired-") else
                "S" if source == "separate" or source.startswith("repeats/") else "H")
        ratio = float(row["shared_prove_ms"]) / float(row["dense_prove_ms"])
        band = "shared" if ratio < .95 else "dense" if ratio > 1.05 else "close"
        if not (isfinite(ratio) and ratio > 0 and isclose(ratio, float(row["ratio"]))
                and band == row["band"]):
            raise ValueError(f"Inconsistent timing for {key}")
        table[key] = (ratio, mark)
    if table.keys() != expected:
        raise ValueError("Missing timing status")
    return table


def paired(n, measured):
    """Exclude trial zero (one warm-up per circuit). Join by trial, never by order."""
    source = f"paired-64-8-{n}.csv"
    rows = records("boundary/" + source)
    times = {(r["mode"], int(r["trial"])): float(r["prove_ms"]) for r in rows}
    keys = {(m, t) for m in ("dense", "shared") for t in range(5)}
    if (len(rows) != len(keys) or times.keys() != keys
            or any(shape(r) != (64, 8, n) for r in rows)
            or not all(isfinite(v) and v > 0 for v in times.values())):
        raise ValueError(f"Expected one warm-up and four paired trials for n={n}")
    dense, gram = ([times[m, t] for t in range(1, 5)] for m in ("dense", "shared"))
    matches = [r for r in measured if r["source"] == source and shape(r) == (64, 8, n)]
    rho = median(gram) / median(dense)
    if len(matches) != 1 or not isclose(float(matches[0]["ratio"]), rho):
        raise ValueError(f"Raw pairs and summary disagree at n={n}")
    return [g/d for g, d in zip(gram, dense)], rho


def matrix(ax, table):
    ax.set(xlim=(0, 4), ylim=(9.4, 0))
    ax.set_axis_off()
    headers = ["Width", "Rank", *(f"{n} clients" for n in CLIENTS)]
    for x, label in zip([-.78, -.27, .5, 1.5, 2.5, 3.5], headers):
        ax.text(x, -.34, label, size=6.5, weight="bold", ha="center", va="center")
    for group, width in enumerate(WIDTHS):
        top = group * 3.2
        ax.text(-.78, top + 1.5, width, ha="center", va="center", weight="bold")
        for index, rank in enumerate(RANKS):
            y = top + index
            ax.text(-.27, y + .5, rank, ha="center", va="center")
            for col, n in enumerate(CLIENTS):
                rho, label = table[width, rank, n]
                color, edge, ink, size = "white", "#BFC9CE", MUTED, 6
                if rho is not None:
                    level = 0 if rho <= .50 else 1 if rho < .95 else 2 if rho <= 1.05 else 3
                    color, edge = COLORS[level], "none"
                    ink = "white" if level == 0 else INK
                    label, size = f"{rho:.3f}  {label}", 6.75
                ax.add_patch(Rectangle((col+.01, y+.027), .98, .946, lw=.55,
                                       facecolor=color, edgecolor=edge))
                ax.text(col+.5, y+.5, label, ha="center", va="center", size=size, color=ink)
    ax.legend(handles=[Patch(fc=c, label=k) for c, k in zip(COLORS, KEYS)],
              loc="upper center", bbox_to_anchor=(.39, -.045), ncol=4,
              borderaxespad=0, handlelength=1.25, handletextpad=.45, columnspacing=1.15)


def local(ax, measured):
    ax.set(xlim=(.60, 1.5), ylim=(4.5, -.5), yticks=range(5), yticklabels=PROBES,
           xticks=[.6, .8, 1, 1.2, 1.4], ylabel="Clients",
           xlabel="Proof generation time ratio (shared Gram / Dense)")
    ax.axvspan(.95, 1.05, color=BAND, lw=0, zorder=0)
    ax.axvline(1, color=MUTED, lw=.65, ls=(0, (3, 2)), zorder=1)
    for i, n in enumerate(PROBES):
        ratios, rho = paired(n, measured)
        if not all(.61 < v < 1.49 for v in [*ratios, rho]):
            raise ValueError("Expand the ratio axis to include the updated timings")
        # Vertical offsets only separate trials. Keep the observed ratios unchanged.
        ax.hlines(i, min(ratios), max(ratios), lw=.7, color="#AAB6BF", zorder=1)
        ax.scatter(ratios, [i + delta for delta in (-.25, -.10, .10, .25)],
                   s=12, facecolors="white", edgecolors=MUTED, lw=.75, zorder=2)
        color = BLUE if rho < .95 else ORANGE if rho > 1.05 else INK
        ax.scatter(rho, i, marker="D", s=22, color=color, lw=0, zorder=3)
    handles = [
        Line2D([], [], marker="o", mec=MUTED, mfc="none", lw=0, ms=3.5, label="Paired trial"),
        Line2D([], [], marker="D", color=INK, lw=0, ms=3.5, label="Ratio of medians"),
        Patch(fc=BAND, label="Within 5%"),
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, 1.005),
              ncol=3, handlelength=1.2, handletextpad=.5, columnspacing=1.2, borderaxespad=0)


def main():
    measured = records("boundary/measured.csv")
    with mpl.rc_context(STYLE):
        fig, (left, right) = panels(71, ("Ratio of median proving times by configuration",
                                        "Paired timings at width 64 and rank 8"),
                                    margins=(53, 8, 26, 31, 53), heading=51)
        matrix(left, cells(measured))
        local(right, measured)
        export(fig, "boundary")


if __name__ == "__main__":
    main()
