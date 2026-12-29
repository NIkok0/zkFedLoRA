"""Rebuild paired descriptive tables without loading training data."""
import csv
import math
from statistics import mean

ARMS = ("factor", "param", "act", "dual", "adaptive")
OUTCOMES = ("passed", "p_exceeded", "a_exceeded", "both_exceeded")


def outcome(layers):
    p = any(not z["pass_p"] for z in layers)
    a = any(not z["pass_a"] for z in layers)
    return OUTCOMES[int(p) + 2*int(a)]


def summarize(rows):
    return dict(rounds=len(rows), **{k: sum(x["outcome"] == k for x in rows) for k in OUTCOMES},
                mean_kl=mean(x["kl"] for x in rows), mean_abs_nll=mean(x["abs_nll"] for x in rows))


def report(out, records):
    layers, rounds, seeds, pairs = [], [], [], []
    assert [s["seed"] for s, _ in records] == list(range(33201, 33213))
    for src, rows in records:
        seed = src["seed"]
        if len(rows) != 4:
            raise ValueError(f"incomplete factor replay for {seed}, no tables written")
        for row, old in zip(rows, src["rows"], strict=True):
            common = dict(seed=seed, round=row["round"], clients=row["n"])
            for arm, entry in {"factor": row, **old["results"]}.items():
                meta = dict(**common, arm=arm)
                data = entry["layers"]
                assert set(data) == {"out_proj", "v_proj"}
                for k, z in data.items():
                    for item in [z] + ([z["pre_round"]] if arm == "factor" else []):
                        for field in ("p", "a"):
                            value = item[field]
                            assert math.isfinite(value) and value >= 0
                            # Floats are for display. Near the limit, use the integer decision.
                            assert type(item["pass_"+field]) is bool
                            if not math.isclose(value, 1/500, rel_tol=1e-15):
                                assert (value < 1/500) == item["pass_"+field]
                    pre = z.get("pre_round", {})
                    layers.append(dict(**meta, layer=k, rank_in=row["ranks"][k], rank_out=z["rank"],
                                       p=z["p"], a=z["a"], pass_p=z["pass_p"], pass_a=z["pass_a"],
                                       pre_p=pre.get("p", ""), pre_a=pre.get("a", ""),
                                       pre_pass_p=pre.get("pass_p", ""), pre_pass_a=pre.get("pass_a", ""),
                                       candidate_sha256=z["hash"]))
                pre = outcome([z["pre_round"] for z in data.values()]) if arm == "factor" else ""
                rounds.append(dict(**meta, outcome=outcome(data.values()), pre_outcome=pre,
                                   max_p=max(z["p"] for z in data.values()),
                                   max_a=max(z["a"] for z in data.values()),
                                   max_rank_in=max(row["ranks"].values()),
                                   max_rank_out=max(z["rank"] for z in data.values()),
                                   kl=entry["kl"], delta_nll=entry["delta"], abs_nll=abs(entry["delta"])))
        matched = {}
        for arm in ARMS:
            subset = [r for r in rounds if r["seed"] == seed and r["arm"] == arm]
            assert [x["round"] for x in subset] == [1, 2, 3, 4]
            matched[arm] = summarize(subset)
            seeds.append(dict(seed=seed, arm=arm, **matched[arm]))
        for arm in ARMS[1:]:
            pairs.append(dict(seed=seed, control=arm, **{
                "factor_minus_control_"+k: matched["factor"][k]-matched[arm][k]
                for k in ("passed", "mean_kl", "mean_abs_nll")}))
    summary = []
    for arm in ARMS:
        group = [x for x in seeds if x["arm"] == arm]
        summary.append(dict(arm=arm, seeds=len(group), seeds_with_failure=sum(x["passed"]<4 for x in group),
                            **{k: sum(x[k] for x in group) for k in ("rounds", *OUTCOMES)},
                            **{k: mean(x[k] for x in group) for k in ("mean_kl", "mean_abs_nll")}))
    for name, data in (("layers", layers), ("rounds", rounds), ("seeds", seeds),
                       ("paired", pairs), ("summary", summary)):
        tmp = out / (name + ".tmp")
        with tmp.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
        tmp.replace(out / (name + ".csv"))
