"""Byte accounting for archived 8-token, width-64 ZTL4 bundles."""
import csv
from pathlib import Path
import struct
import sys
from statistics import median

HERE = Path(__file__).resolve().parent


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (HERE / name).open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def parse(b, rank):
    if rank not in (4, 5, 8) or b[:4] != b"ZTL4" or len(b) < 16844:
        raise ValueError("unsupported bundle")
    m, a = struct.unpack_from(">II", b, 16836)
    if len(b) != 16844 + m + a or a != 164 or b[16844:16848] != b"ZMG1":
        raise ValueError("bad frame")
    r = 2 if rank == 4 else 3
    rel = 4 + sum(256 + 416 * k for k in (6, 6, r, 3, 3, r))
    offset = 16844 + rel
    for k in (9, 9, 6+r, 6+r, 3+r, 3+r, 9, 6+r, 6+r, 9):
        if b[offset:offset+4] != b"ZHO1":
            raise ValueError("bad opening")
        offset += 196 + 64*k
    if offset != 16844 + m:
        raise ValueError("bad matrix length")
    return dict(frame=12, commitments=320, mask=32, digests=64, blind=32,
                response=16384, relations=rel, openings=m-rel, arithmetic=a)


def audit(root):
    rows = []
    for p in read(HERE.parent / "tinystories_protocol_cost/payloads.csv"):
        mode, i, layer, rank = (p[k] for k in ("mode", "round", "layer", "r"))
        base = root / {"dynamic": "dyn", "fixed8": "p0/fixed8/chains"}[mode]
        sub = base / layer / f"round-{i}" / "submissions"
        parts = [parse((sub / f"client-{c}/step-{s}/decoder.bin").read_bytes(), int(rank))
                 for c in (7, 9, 11, 13) for s in (0, 1)]
        totals = {k: sum(d[k] for d in parts) for k in parts[0]}
        if sum(totals.values()) != int(p["bundles"]):
            raise ValueError("payload mismatch")
        rows.append(dict(mode=mode, round=i, layer=layer, rank=rank, count=len(parts), **totals))
    save("components.csv", rows)


def summarize():
    trials = read(HERE / "trials.csv")
    result = []
    for rank in ("4", "5", "8"):
        for mode in ("point", "tensor", "joint"):
            group = [t for t in trials if t["rank"] == rank and t["mode"] == mode]
            if sorted(int(t["trial"]) for t in group) != list(range(1, 7)):
                raise ValueError("incomplete trials")
            fields = list(group[0])[3:]
            vals = [{k: int(t[k]) for k in fields} for t in group]
            if len({(t["relations"], t["openings"]) for t in vals}) != 1:
                raise ValueError("variable lengths")
            for t in vals:
                t["commit_prove_us"] = sum(t[k] for k in ("commit_us", "relations_us", "openings_us"))
            result.append(dict(rank=rank, mode=mode, **{k: median(t[k] for t in vals) for k in vals[0]}))
    return result


def paired():
    data = read(HERE / "trials.csv")
    result = []
    for rank in ("4", "5", "8"):
        for base, variant in (("point", "tensor"), ("tensor", "joint")):
            ratios = []
            shares = []
            ipa = []
            for trial in range(1, 7):
                group = {t["mode"]: t for t in data if t["rank"] == rank and t["trial"] == str(trial)}
                cost = {k: sum(int(t[x]) for x in ("commit_us", "relations_us", "openings_us"))
                        for k, t in group.items()}
                ratios.append(cost[variant] / cost[base])
                row = group[variant]
                shares.append(int(row["openings_us"]) / cost[variant])
                ipa.append((int(row["ipa_generators_us"]) + int(row["ipa_cross_us"])) / int(row["openings_us"]))
            result.append(dict(rank=rank, base=base, variant=variant,
                               faster=sum(v < 1 for v in ratios),
                               median_time_ratio=round(median(ratios), 4),
                               variant_opening_pct=round(100*median(shares), 2),
                               variant_ipa_fold_cross_pct_of_opening=round(100*median(ipa), 2)))
    return result


def project(medians):
    sizes = {(m["rank"], m["mode"]): int(m["relations"] + m["openings"]) for m in medians}
    components = read(HERE / "components.csv")
    payloads = read(HERE.parent / "tinystories_protocol_cost/payloads.csv")
    result = []
    for mode in ("dynamic", "fixed8"):
        saving = total = bundles = response = 0
        for c, p in zip(components, payloads, strict=True):
            if c["mode"] != mode:
                continue
            n, r = int(c["count"]), c["rank"]
            if sizes[r, "tensor"] * n != int(c["relations"]) + int(c["openings"]):
                raise ValueError("baseline mismatch")
            saving += n * (sizes[r, "tensor"] - sizes[r, "joint"])
            total += int(p["transcript"])
            bundles += int(p["bundles"])
            response += int(c["response"])
        result.append(dict(mode=mode, bundles=bundles, response=response, transcript=total,
                           projected_saving=saving, projected_transcript=total-saving,
                           projected_pct=round(100*saving/total, 3)))
    return result


if __name__ == "__main__":
    if len(sys.argv) > 1:
        audit(Path(sys.argv[1]))
    rows = summarize()
    save("medians.csv", rows)
    save("projection.csv", project(rows))
    save("paired.csv", paired())
