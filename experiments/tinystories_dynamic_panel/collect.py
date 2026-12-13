"""Audit raw training digests, export scalar measurements, compare matched budgets."""
import csv
import random
import sys
from pathlib import Path
from statistics import mean, stdev

from zkfedlora.tinystories_dynamic_panel import FIXED, SCHEDULES, INITIAL_SEEDS, threshold


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(path, rows):
    with path.open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def export(folder):
    result = []
    for seed in INITIAL_SEEDS:
        raw = read(folder/f"{seed}.csv")
        if len(raw) != 64:
            raise ValueError("partial training")
        for mode in (*FIXED, *SCHEDULES):
            group = [r for r in raw if r["mode"] == mode]
            if any(a["end"] != b["start"] for a, b in zip(group, group[1:])):
                raise ValueError("broken training digest")
            if seed == 20261214 and mode in ("fixed4", "fixed8", "standard"):
                ref = Path(__file__).resolve().parent.parent/"tinystories_dynamic_loop"
                baseline = read(ref/("zk.csv" if mode == "standard" else mode+".csv"))
                for a, b in zip(group, baseline, strict=True):
                    if any(a[k] != b[k] for k in ("start", "end", "v_sse", "out_sse")):
                        raise ValueError("previous experiment mismatch")
            for r in group:
                result.append({k: v for k, v in r.items() if k not in ("start", "end")})
    save(folder/"rounds.csv", result)


def summarize(folder):
    data = read(folder/"rounds.csv")
    if len(data) != 768:
        raise ValueError("missing rows")
    totals, summary, contrasts = [], [], []
    for schedule, units in SCHEDULES.items():
        paired = {}
        for mode in (*FIXED, schedule):
            values = []
            for seed in INITIAL_SEEDS:
                rows = [r for r in data if int(r["seed"]) == seed and r["mode"] == mode]
                if [int(r["round"]) for r in rows] != list(range(1, 9)):
                    raise ValueError("missing rounds")
                r, forced = FIXED.get(mode, (4, None))
                passed = certs = up = down = size = 0
                for a, unit in zip(rows, units):
                    k = int(a["output_rank"])
                    if (int(a["input_rank"]) != r or (forced and k != forced)
                            or int(a["adapter_bytes"]) != 2048*(8+r+k)
                            or int(a["threshold"]) != threshold(2 if forced else unit)
                            or int(a["out_threshold"]) != threshold(2)):
                        raise ValueError("unexpected rank, size or policy")
                    ok = int(a["v_sse"]) <= threshold(unit) and int(a["out_sse"]) <= threshold(2)
                    passed += ok
                    certs += int(ok and int(a["terms"]) > 0 and int(a["lower"]) > threshold(unit))
                    up += k > r
                    down += k < r
                    size += int(a["adapter_bytes"])
                    r = k
                values.append(dict(schedule=schedule, mode=mode, seed=seed, passes=passed, certified=certs,
                    up=up, down=down, sequence="-".join(a["output_rank"] for a in rows),
                    kib=size/1024, nll=float(rows[-1]["final_nll"])))
            paired[mode] = values
            totals.extend(values)
            summary.append(dict(schedule=schedule, mode=mode, rounds=sum(a["passes"] for a in values),
                complete=sum(a["passes"] == 8 for a in values), certified=sum(a["certified"] for a in values),
                increases=sum(a["up"] for a in values), decreases=sum(a["down"] for a in values),
                bidirectional=sum(bool(a["up"] and a["down"]) for a in values),
                mean_kib=round(mean(a["kib"] for a in values), 4),
                mean_nll=round(mean(a["nll"] for a in values), 8),
                sd_nll=round(stdev(a["nll"] for a in values), 8)))
        for baseline in FIXED:
            delta = [a["nll"]-b["nll"] for a, b in zip(paired[schedule], paired[baseline])]
            rng = random.Random(20261214)
            draws = sorted(sum(rng.choices(delta, k=12))/12 for _ in range(10000))
            contrasts.append(dict(schedule=schedule, baseline=baseline, delta_nll=round(mean(delta), 8),
                bootstrap_low=round(draws[249], 8), bootstrap_high=round(draws[9749], 8),
                lower_nll=sum(x < 0 for x in delta), tied=sum(x == 0 for x in delta)))
    save(folder/"by_seed.csv", totals)
    save(folder/"summary.csv", summary)
    save(folder/"paired.csv", contrasts)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    if "--raw" in sys.argv:
        export(folder)
    summarize(folder)
