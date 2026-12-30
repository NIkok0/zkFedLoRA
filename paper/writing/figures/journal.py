"""Common physical layout and direct vector export for the two paper figures."""
import csv
import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[2] / "experiments/results/utility"
INK, MUTED = "#17232D", "#516371"
BLUE, ORANGE = "#006AA1", "#AD4804"
PALE, BAND = "#E2F1F8", "#EBEEF1"
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "text.color": INK, "axes.labelcolor": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": .65, "axes.edgecolor": INK, "axes.labelpad": 4,
    "xtick.color": INK, "ytick.color": INK, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.frameon": False, "legend.fontsize": 6.5,
    "svg.fonttype": "none", "svg.hashsalt": "zkFedLoRA", "pdf.fonttype": 42,
}


def records(path):
    with (DATA / path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def panels(height_mm, titles, *, margins, heading):
    """Fixed print margins in points. Both axes share the same drawing rectangle."""
    width_mm = 181.5
    fig, axes = plt.subplots(1, 2, figsize=(width_mm / 25.4, height_mm / 25.4))
    w, h = fig.get_size_inches() * 72
    left, right, bottom, top, gap = margins
    width = (w - left - right - gap) / 2
    fig.subplots_adjust(left=left/w, right=1-right/w, bottom=bottom/h,
                        top=1-top/h, wspace=gap/width)
    for ax, letter, title in zip(axes, "ab", titles):
        ax.tick_params(length=2.5, width=.6, pad=2.5)
        x, y = -heading / width, 1 + (top-10) / (h-top-bottom)
        ax.text(x, y, letter, transform=ax.transAxes, size=8.5, weight="bold", va="baseline")
        ax.text(x+13/width, y, title, transform=ax.transAxes, size=7.5, weight="bold",
                va="baseline")
    return fig, axes


def export(fig, name):
    fig.canvas.draw()
    # A normal rebuild needs only Matplotlib. Enable the independent print audit
    # by placing the external audit tools on PYTHONPATH and setting FIGURE_QA.
    if directory := os.environ.get("FIGURE_QA"):
        from audit_panel_alignment import require_matplotlib_panel_alignment
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        require_matplotlib_panel_alignment(
            fig, json_out=out / f"{name}.alignment.json", require_panel_labels=True,
            strict=True, tolerance_pt=1.5, gutter_tolerance_pt=1.5,
        )
        fig.savefig(out / f"{name}.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    svg = HERE / f"{name}.svg"
    fig.savefig(svg, metadata={"Date": None})
    svg.write_text("".join(line.rstrip() + "\n" for line in svg.read_text(encoding="utf-8").splitlines()),
                   encoding="utf-8")
    fig.savefig(HERE.parents[1] / "figures" / f"{name}.pdf",
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
