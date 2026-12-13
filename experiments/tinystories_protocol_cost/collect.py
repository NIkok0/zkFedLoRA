"""Recompute costs from published measurements without model, keys or witnesses."""
import csv
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, median

MODES = ("dense", "gram", "minimum", "short")
UPLOAD = ("bundles", "statements", "uploads_json")
PUBLIC = ("plan", "receipt", "agg_plan", "agg_proof", "candidate")
LIMIT = (4 * 65536**2)**2 // 500**2


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def timings(rows):
    if len(rows) != 32:
        raise ValueError("expected 32 proofs")
    for i in range(1, 9):
        group = [r for r in rows if int(r["round"]) == i]
        if (len(group) != 4 or {r["mode"] for r in group} != set(MODES)
                or len({(r["plan_hash"], r["upper"], r["threshold"]) for r in group}) != 1
                or len({r["vk_sha256"] for r in group}) != 4):
            raise ValueError("unmatched comparison")
        for r in group:
            joint = r["mode"] in ("minimum", "short")
            if (int(r["threshold"]) != LIMIT or not 0 <= int(r["upper"]) <= LIMIT
                    or (joint and not LIMIT < int(r["lower"]))
                    or int(r["input_rank"]) != (4 if i == 1 else 5) or r["output_rank"] != "5"
                    or r["verified"] != "1" or int(r["rejected_by_minimum"]) != int(not joint)
                    or int(r["proof_bytes"]) <= 0):
                raise ValueError("invalid certificate measurements")
    result = []
    for mode in MODES:
        selected = [r for r in rows if r["mode"] == mode]
        if Counter(int(r["position"]) for r in selected) != Counter({i: 2 for i in range(1, 5)}):
            raise ValueError("unbalanced execution order")
        for shape in ("4-5", "5-5", "all"):
            part = [r for r in selected if shape == "all" or r["input_rank"] == shape[0]]
            metrics = {f"mean_{field}": round(mean(float(r[field]) for r in part), 4)
                       for field in ("constraints", "prove_cli_ms", "solve_ms", "groth16_ms",
                                     "verify_cli_ms", "verify_core_ms", "proof_bytes")}
            result.append(dict(mode=mode, shape=shape, n=len(part), **metrics,
                               median_prove_cli_ms=round(median(float(r["prove_cli_ms"]) for r in part), 4)))
    return result


def accounting(rows):
    if len(rows) != 32:
        raise ValueError("incomplete payload records")
    totals = []
    for mode in ("fixed8", "dynamic"):
        selected = [r for r in rows if r["mode"] == mode]
        if {(r["layer"], int(r["round"])) for r in selected} != {
                (layer, i) for layer in ("out_proj", "v_proj") for i in range(1, 9)}:
            raise ValueError("missing projection round")
        for r in selected:
            up = sum(int(r[k]) for k in UPLOAD)
            pub = sum(int(r[k]) for k in PUBLIC)
            if (up, pub, up+pub, up+4*pub) != tuple(int(r[k]) for k in
                                                   ("upload", "publication", "transcript", "unicast")):
                raise ValueError("inconsistent payload accounting")
        totals.append({k: sum(int(r[k]) for r in selected)
                       for k in (*UPLOAD, *PUBLIC, "upload", "publication", "transcript", "unicast")})
    a, b = totals
    return [dict(category=k, fixed8=a[k], dynamic=b[k], saved_bytes=a[k]-b[k],
                 savings_pct=round(100*(1-b[k]/a[k]), 4)) for k in a]


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    save(folder/"timings.csv", timings(read(folder/"paired.csv")))
    save(folder/"communication.csv", accounting(read(folder/"payloads.csv")))
