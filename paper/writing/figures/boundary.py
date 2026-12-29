"""Render the main grid from archived summaries. Run from any directory."""
import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[2] / "experiments/results/utility/boundary"
INK, MUTED = "#152d43", "#486379"
FILL = {"shared": "#c4e9de", "close": "#e3e9ef", "dense": "#ffcfae"}
WIDTHS, RANKS, CLIENTS = (64, 128, 256), (2, 4, 8), (2, 4, 8, 16)


def rows(name):
    with (DATA / name).open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            yield tuple(int(row[k]) for k in ("width", "rank", "clients")), row


def cells():
    grid = dict(rows("grid.csv"))
    expected = {(d, r, n) for d in WIDTHS for r in RANKS for n in CLIENTS}
    if set(grid) != expected:
        raise ValueError("Check the grid dimensions before plotting")
    table = {key: ("Missing", "Dense", None) for key in grid if grid[key]["timing"] == "pending"}
    for key, row in rows("measured.csv"):
        if row["grid"] != "1":
            continue
        if row["band"] == "cross_host":
            table.setdefault(key, ("Split", "hosts", None))
            continue
        if key in table and table[key][0] != "Split":
            raise ValueError(f"Review duplicate measurements or stale grid for {key}")
        source = row["source"]
        mark = ("A" if source.startswith("paired-") else
                "S" if source == "separate" or source.startswith("repeats/") else "H")
        ratio = float(row["shared_prove_ms"]) / float(row["dense_prove_ms"])
        band = "shared" if ratio < .95 else "dense" if ratio > 1.05 else "close"
        if abs(ratio - float(row["ratio"])) > 1e-9 or band != row["band"]:
            raise ValueError(f"Inconsistent timing for {key}")
        table[key] = (f"{ratio:.3f}", mark, band)
    if set(table) != expected:
        raise ValueError("Missing timing status")
    return table


def main():
    table = cells()
    with mpl.rc_context({"font.family": "DejaVu Sans", "text.color": INK,
                         "svg.fonttype": "none", "svg.hashsalt": "zkFedLoRA-grid"}):
        fig = plt.figure(figsize=(11.6, 3.95))
        fig.text(.026, .925, "Proving time    /    shared Gram ÷ Dense", weight="bold", size=14)
        fig.text(.026, .85, "Ratio of medians     •     Lower values favor shared Gram", size=10, color=MUTED)
        for i, (band, label) in enumerate([("shared", "Gram leads"), ("close", "Within 5%"), ("dense", "Dense leads")]):
            x = .556 + i * .146
            fig.add_artist(Rectangle((x, .894), .015, .043, transform=fig.transFigure, fc=FILL[band]))
            fig.text(x + .021, .915, label, size=9.5, va="center")
        for index, width in enumerate(WIDTHS):
            ax = fig.add_axes([.061 + index * .313, .175, .293, .51])
            ax.set(xlim=(0, 4), ylim=(3, 0))
            ax.set_axis_off()
            ax.text(0, -.59, f"Width {width}", weight="bold", size=11.5)
            for j, n in enumerate(CLIENTS):
                ax.text(j + .5, -.17, str(n), ha="center", size=10, color=MUTED)
            for i, r in enumerate(RANKS):
                if index == 0:
                    ax.text(-.10, i + .5, f"r = {r}", ha="right", va="center", size=10, color=MUTED)
                for j, n in enumerate(CLIENTS):
                    val, tag, band = table[width, r, n]
                    ax.add_patch(Rectangle((j + .018, i + .022), .964, .956,
                                           fc=FILL.get(band, "#f7f8fa"),
                                           ec="none" if band else "#c6d1dc"))
                    if band:
                        ax.text(j + .5, i + .42, val, ha="center", va="center", weight="bold", size=11.3)
                        ax.text(j + .5, i + .76, tag, ha="center", va="center", color=MUTED, size=8.7)
                    else:
                        ax.text(j + .5, i + .5, val + "\n" + tag, ha="center", va="center", color=MUTED, size=9.3)
        fig.text(.061, .066, "Columns = clients      •      A = alternating order      •      S = separate processes      •      H = reused measurements",
                 size=10, color=MUTED)
        svg = HERE / "boundary.svg"
        fig.savefig(svg, metadata={"Date": None})
        plt.close(fig)
        svg.write_text("".join(line.rstrip() + "\n" for line in svg.read_text().splitlines()))


if __name__ == "__main__":
    main()
