"""Check paired measurements and estimate a matrix-only wire substitution."""
import csv
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (HERE / name).open("w", newline="") as f:
        out = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def check(condition):
    if not condition:
        raise ValueError("inconsistent paired experiment")


def summarize(rows):
    check(len(rows) == 36)
    summary = []
    for rank in (4, 5, 8):
        rel, opening = (5924, 6952) if rank == 4 else (5028, 7336)
        pairs = []
        for trial in range(1, 7):
            group = [t for t in rows if int(t["rank"]) == rank and int(t["trial"]) == trial]
            order = ["joint", "fold"]
            check([t["mode"] for t in group] == (order if trial % 2 else order[::-1]))
            pair = {}
            for t in group:
                mode = t["mode"]
                check(int(t["relations"]) == rel)
                check(int(t["openings"]) == (opening if mode == "joint" else 1028))
                d = {k: int(v) for k, v in t.items() if k.endswith("_us")}
                d["total_us"] = d["commit_us"] + d["relations_us"] + d["openings_us"]
                check(all(v > 0 for v in d.values()))
                pair[mode] = d
            check(pair["joint"]["commit_us"] == pair["fold"]["commit_us"])
            pairs.append(pair)
        result = dict(rank=rank, joint_bytes=rel+opening, fold_bytes=rel+1028)
        for k in ("openings_us", "total_us", "verify_us"):
            for mode in ("joint", "fold"):
                result[mode+"_"+k] = median(p[mode][k] for p in pairs)
            ratios = [p["joint"][k]/p["fold"][k] for p in pairs]
            result[k+"_speedup"] = round(median(ratios), 3)
            result[k+"_wins"] = sum(x > 1 for x in ratios)
        summary.append(result)
    return summary


def project(summary):
    sizes = {s["rank"]: s for s in summary}
    base = HERE.parent / "tinystories_bundle"
    totals = []
    for p in read(base / "projection.csv"):
        rows = [c for c in read(base / "components.csv") if c["mode"] == p["mode"]]
        check(sum(int(c["count"]) for c in rows) == 128)
        original = int(p["transcript"])
        other = original - sum(int(c["relations"])+int(c["openings"]) for c in rows)
        def estimate(key):
            return other + sum(int(c["count"])*sizes[int(c["rank"])][key] for c in rows)
        joint, fold = estimate("joint_bytes"), estimate("fold_bytes")
        check(joint == int(p["projected_transcript"]))
        totals.append(dict(policy=p["mode"], archived=original, joint=joint, fold=fold,
                           pct_vs_archived=round(100*(1-fold/original), 3),
                           pct_vs_joint=round(100*(1-fold/joint), 3)))
    return totals


if __name__ == "__main__":
    summary = summarize(read(HERE / "trials.csv"))
    save("summary.csv", summary)
    save("projection.csv", project(summary))
