"""Offline certificate coverage on integer targets. Does not issue ZK proofs."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from .aggregation_error_bench import candidate_for, gram_squared
from .rank_lower_bound import prefix_bounds, verify_bound, verify_dominance
from .tinystories_aggregation_loop import CLIENTS, WEIGHTS, error_squared, weight_sum
from .tinystories_federated_bench import adapter_from_json, read_json


def archives(root):
    for r in (4, 8):
        d = root/f"rank-lift-audit-{r}"
        yield r, d, d/"fixed-witness.json"
    d = root/"svd-chain/v_proj/round-1"
    yield 4, d, d/"private/aggregation-witness.json"
    for r, name, count in [(4, "joint-projection-paired-proof", 2), (8, "joint-value-rank8-proof", 3)]:
        for i in range(1, count+1):
            suffix = f"v_proj/round-{i}"
            yield r, root/name/"chains"/suffix, root/name/"private"/suffix/"aggregation-witness.json"


def offline_reference(target, k, max_terms=9):
    # SVD only proposes. Exact positive-definiteness checks establish
    # a reference lower bound for rank k-1 with wider offline coordinates.
    _, s, vt = np.linalg.svd(np.asarray(target.rows, dtype=float), full_matrices=False)
    end = min(k+max_terms-1, int(np.count_nonzero(s >= 1)))
    q = np.rint(vt[:end].T * (1 << 40)).astype(np.int64).tolist()
    for slack in (1e-6, 1e-5, 1e-4, 1e-3):
        bounds = [int(v*v*(1-slack)) for v in s[k-1:end]]
        try:
            return verify_bound(target.rows, k-1, 0, dict(columns=q, bounds=bounds))
        except ValueError:
            continue
    raise ValueError("no independent lower bound")


def sweep(root):
    seen = set()
    for r, folder, path in archives(root):
        raw = read_json(path)["clients"]
        if raw != [read_json(folder/f"submissions/client-{cid}/step-1/adapter.json") for cid in CLIENTS]:
            raise ValueError("unexpected client data")
        clients = [adapter_from_json(c, rank=r) for c in raw]
        factors = [(c.b.rows, c.a.rows) for c in clients]
        target = weight_sum(clients)
        fingerprint = hashlib.sha256(json.dumps(target.rows).encode()).hexdigest()
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        for k in range(4 if r == 4 else 5, 10 if r == 4 else 11):
            out = adapter_from_json(candidate_for(target, WEIGHTS, k), rank=k)
            upper = error_squared(target, out)
            if upper != gram_squared(clients, out, WEIGHTS):
                raise ValueError("residual mismatch")
            ref = offline_reference(target, k)
            if upper >= ref:
                raise ValueError(f"uncertified reference interval {folder} {k}")
            limits = {}
            for shift in (16, 20, 25, "balanced"):
                w = prefix_bounds(target.rows, k, 6, 25 if shift == "balanced" else shift, balance=shift == "balanced")
                # Inactive terms impose no dominance condition in the circuit.
                if sum(w["bounds"]):
                    verify_dominance(factors, k-1, 0, w, client_rank=r)
                for terms in (1, 3, 6):
                    limits[f"{shift if shift == 'balanced' else 'b'+str(shift)}_t{terms}"] = sum(w["bounds"][:terms])
            for fraction in (0, 500, 900, 990, 999):
                threshold = upper + (ref-upper)*fraction//1000
                yield dict(source=str(folder.relative_to(root)), client_rank=r, output_rank=k,
                           fraction_per_mille=fraction, upper=upper, threshold=threshold, reference=ref,
                           **limits)


if __name__ == "__main__":
    with Path(sys.argv[2]).open("x") as f:
        for row in sweep(Path(sys.argv[1])):
            if not f.tell():
                writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
