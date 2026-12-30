"""Figure 1. Same candidate pool, paired selection rules, unchanged thresholds."""
from collections import Counter
from math import isfinite

import matplotlib as mpl

from journal import BLUE, MUTED, ORANGE, PALE, STYLE, export, panels, records

LIMIT = 1 / 500
EXAMPLE = (33201, 1)
ARMS = ("param", "act", "dual", "adaptive")


def selections():
    """Group by training input before comparing rules. Integer verdicts are authoritative."""
    rounds = {}
    for row in records("ablation/rounds.csv"):
        key = int(row["seed"]), int(row["round"])
        arm = row["arm"]
        group = rounds.setdefault(key, {})
        if arm in group or arm not in ARMS:
            raise ValueError(f"Unexpected or repeated selection at {key}, {arm}")
        errors = tuple(float(row["max_" + m]) / LIMIT for m in ("p", "a"))
        if not all(isfinite(v) and v >= 0 for v in errors):
            raise ValueError(f"Invalid errors at {key}, {arm}")
        if (max(errors) <= 1) != bool(int(row["both"])):
            raise ValueError(f"Displayed errors disagree with integer verdict at {key}, {arm}")
        if arm != "adaptive" and int(row["max_rank"]) != 8:
            raise ValueError(f"Unexpected rank at {key}, {arm}")
        group[arm] = errors
        if arm == "adaptive":
            group["rank"] = int(row["max_rank"])
    expected = {(s, r) for s in range(33201, 33213) for r in range(1, 5)}
    if rounds.keys() != expected or any(set(g) != {*ARMS, "rank"} for g in rounds.values()):
        raise ValueError("Expected 12 seeds, four rounds and four rules per input")
    return rounds


def guides(ax, ticks, lo, hi):
    ax.set(xlim=(lo, hi), ylim=(lo, hi), xticks=ticks, yticks=ticks)
    for line in (ax.axvline, ax.axhline):
        line(1, color=MUTED, lw=.65, ls=(0, (3, 2)), zorder=1)


def example(ax, group):
    guides(ax, [.6, .8, 1, 1.2], .52, 1.26)
    ax.set(xlabel="Parameter error / limit", ylabel="Activation error / limit")
    ax.fill_between([.52, 1], .52, 1, color=PALE, zorder=0)
    ax.text(.55, .56, "Both limits met", color=BLUE, size=6.5)
    for arm, label, marker, color, offset, align in [
        ("param", "Parameter-first", "^", MUTED, (-7, 0), "right"),
        ("act", "Activation-first", "s", MUTED, (7, 0), "left"),
        ("dual", "Joint selection", "D", BLUE, (-7, 0), "right"),
    ]:
        x, y = group[arm]
        ax.scatter(x, y, marker=marker, s=24, c=color, lw=0, zorder=3)
        ax.annotate(label, (x, y), xytext=offset, textcoords="offset points",
                    color=color, ha=align, va="center", weight="bold" if arm == "dual" else "normal")


def matched(ax, rounds):
    guides(ax, [.25, .5, .75, 1, 1.25], .10, 1.35)
    ax.set(xlabel="Better single-objective score / limit", ylabel="Joint score / limit")
    ax.plot([.1, 1.35], [.1, 1.35], lw=.6, color="#9BA9B2", zorder=0)
    categories = Counter()
    for key, group in sorted(rounds.items()):
        # Compare the better whole rule post hoc, never mix projections across rules.
        x = min(max(group["param"]), max(group["act"]))
        y, retry = max(group["dual"]), max(group["adaptive"])
        if y > x or (y <= 1 and (group["adaptive"] != group["dual"] or group["rank"] != 8)):
            raise ValueError(f"Check common candidate pool and rank rule at {key}")
        if x <= 1:
            ax.scatter(x, y, s=10, ec=MUTED, fc="none", lw=.65, zorder=2)
            categories["single"] += 1
        elif y <= 1:
            ax.scatter(x, y, marker="D", s=18, color=BLUE, lw=0, zorder=4)
            categories["joint"] += 1
        else:
            if key != (33209, 1) or group["rank"] != 9 or retry > 1:
                raise ValueError(f"Revisit the higher-rank case at {key}")
            ax.scatter(x, y, marker="^", s=16, color=ORANGE, lw=0, zorder=4)
            ax.annotate("", xy=(x, retry), xytext=(x, y),
                        arrowprops=dict(arrowstyle="->", color=ORANGE, lw=.9,
                                        shrinkA=4, shrinkB=4))
            ax.scatter(x, retry, marker="s", s=19, color=ORANGE, lw=0, zorder=4)
            ax.annotate("Rank 9", (x, retry), xytext=(-6, 0), textcoords="offset points",
                        ha="right", va="center", color=ORANGE, weight="bold")
            categories["retry"] += 1
    if categories != {"single": 44, "joint": 3, "retry": 1}:
        raise ValueError("Update the matched counts and caption before publication")
    for y, label, m, color in [
        (1.27, "One or both single rules passed (44)", "o", MUTED),
        (1.17, "Only joint selection passed at rank 8 (3)", "D", BLUE),
        (1.07, "All three rules failed at rank 8 (1)", "^", ORANGE),
    ]:
        ax.scatter(.16, y, marker=m, s=13, ec=color, fc="none" if m == "o" else color, lw=.65)
        ax.text(.215, y, label, va="center", size=6.5, color=color)


def main():
    rounds = selections()
    with mpl.rc_context(STYLE):
        fig, (left, right) = panels(62, ("Candidate choice at rank 8", "Matched outcomes across 48 rounds"),
                                    margins=(32, 8, 26, 17, 43), heading=30)
        example(left, rounds[EXAMPLE])
        matched(right, rounds)
        export(fig, "motivation")


if __name__ == "__main__":
    main()
