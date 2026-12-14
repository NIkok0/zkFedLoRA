"""Validate the measured cohort and compute paired speed ratios."""
import csv
from collections import Counter
from itertools import permutations
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
MODES = ("original", "joint", "fold", "compact")
MATRIX = {4: (17644, 12876, 6952, 6952), 5: (18860, 12364, 6056, 6056)}
TIMERS = ("linked_us", "compact_us", "arithmetic_us", "prove_us", "prove_cpu_us", "verify_us")


def read(path):
    with path.open() as f:
        return [{k: v if k in ("mode", "statement_sha256") else int(v)
                 for k, v in row.items()} for row in csv.DictReader(f)]


def write(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def validate(rows):
    require(len(rows) == 64, "expected 64 trials")
    seen = set()
    groups = {}
    for rank in MATRIX:
        orders = Counter()
        positions = Counter()
        pairs = []
        for client in (7, 9, 11, 13):
            for step in (0, 1):
                group = [r for r in rows if (r["rank"], r["client"], r["step"]) == (rank, client, step)]
                require([r["position"] for r in group] == list(range(4)), "missing or reordered trials")
                require({r["mode"] for r in group} == set(MODES), "variant coverage")
                digest = group[0]["statement_sha256"]
                require(len(bytes.fromhex(digest)) == 32 and digest not in seen, "invalid or repeated statement")
                seen.add(digest)
                for r in group:
                    require(r["statement_sha256"] == digest and r["round"] == rank-3, "unmatched input")
                    positions[step,r["mode"],r["position"]] += 1
                    n = MATRIX[rank][MODES.index(r["mode"])]
                    compact = r["mode"] == "compact"
                    require(r["matrix_bytes"] == n and r["groth16_bytes"] == 164 and
                            r["bundle_bytes"] == n + 164 + (1232 if compact else 16844), "frame sizes")
                    require(all(r[k] > 0 for k in TIMERS if k != "compact_us"), "timing")
                    require(r["compact_us"] >= int(compact) and
                            r["prove_us"] >= r["linked_us"]+r["compact_us"]+r["arithmetic_us"], "stage accounting")
                orders.update((a["mode"], b["mode"]) for a,b in zip(group, group[1:]))
                pairs.append({r["mode"]:r for r in group})
        require(len(positions) == 32 and set(positions.values()) == {1}, "position imbalance")
        require(orders == Counter({p:2 for p in permutations(MODES,2)}), "predecessor imbalance")
        groups[rank] = pairs
    return groups


def analyze(rows):
    summary, paired = [], []
    for rank, pairs in validate(rows).items():
        for mode in MODES:
            group = [p[mode] for p in pairs]
            timers = {k: median(r[k] for r in group) for k in TIMERS}
            share = median(100*r["arithmetic_us"]/r["prove_us"] for r in group)
            summary.append(dict(rank=rank, mode=mode, count=len(group), bundle_bytes=group[0]["bundle_bytes"],
                                **timers, arithmetic_pct=round(share, 3)))
        for a,b in (("original","joint"),("joint","fold"),("fold","compact"),("original","compact")):
            ratio = {}
            for k in ("linked_us","arithmetic_us","prove_us","prove_cpu_us","verify_us"):
                values = [p[a][k]/p[b][k] for p in pairs]
                ratio[k+"_ratio"] = round(median(values), 4)
                ratio[k+"_wins"] = sum(v > 1 for v in values)
            saved = 100*(1-pairs[0][b]["bundle_bytes"]/pairs[0][a]["bundle_bytes"])
            paired.append(dict(rank=rank, baseline=a, variant=b, byte_savings_pct=round(saved,3), **ratio))
    return summary, paired


if __name__ == "__main__":
    summary, paired = analyze(read(HERE/"trials.csv"))
    write(HERE/"summary.csv", summary)
    write(HERE/"paired.csv", paired)
