"""Numerical audit of P3.3.2, with the original trajectory and immutable approvals."""
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"ablation"))
import numerics as num
from certificate import lower_bound, recheck

DEPTHS = (0, 3, 7, 15, 31)
LIMIT = .002


def metric(d, t, x):
    g = np.eye(d)*(t/2**48) + (x/2**24).T @ (x/2**24)
    g *= d/np.trace(g)
    return g


def raw(adapter):
    return {"b": [a for row in adapter.b.rows for a in row],
            "a": [a for row in adapter.a.rows for a in row]}


def measure(adapter, total, n, t, x):
    kp, ka, den = num.integer_scores(n*num.integer(adapter)-total, n, t, x)
    return dict(**num._report(kp, ka, den), rank=len(adapter.a.rows),
                hash=num.sha(raw(adapter))), kp, ka, den


def probe(target, total, n, t, x, rank, certify=False):
    g = metric(len(total), t, x)
    root_g = np.sqrt(np.linalg.eigvalsh(g)[-1])
    low, high = 0., 1.
    tested, checkpoints, options = [], [], {}
    start = time.perf_counter()
    for i in range(33):
        w = float(i) if i < 2 else (low+high)/2
        m = (1-w)*np.eye(len(g))+w*g
        _, sig, vt = np.linalg.svd(np.linalg.cholesky(m).T @ target, full_matrices=False)
        v = vt[:rank].T
        y = target @ v @ v.T
        e = y-target
        a, b = np.sum(e*e), np.sum(e*(g@e))
        if i >= 2:
            if b > a:
                low = w
            else:
                high = w
        u, s, rot = np.linalg.svd(y, full_matrices=False)
        scale = np.sqrt(s[:rank])
        left, right = u[:, :rank]*scale, scale[:, None]*rot[:rank]
        encoded = num.quantized_factors(left, right)
        assert all(-2**31 <= v < 2**31 for side in encoded.values() for v in side)
        candidate = num.adapter_from_json(encoded, rank=rank)
        report, kp, ka, den = measure(candidate, total, n, t, x)
        options.setdefault(report["hash"], (candidate, report, kp, ka))
        dl = np.linalg.norm(np.asarray(candidate.b.rows)/65536-left)
        dr = np.linalg.norm(np.asarray(candidate.a.rows)/65536-right)
        gap = dl*np.linalg.norm(right, 2)+dr*np.linalg.norm(left, 2)+dl*dr
        before = max(a,b) <= LIMIT**2
        margin = min(LIMIT-np.sqrt(a)-gap, LIMIT-np.sqrt(b)-root_g*gap)
        assert margin < 0 or num.passes(report)
        phi = float(sig[rank:]@sig[rank:])
        tested.append(dict(i=i, w=w, phi=phi, pre_p=float(np.sqrt(a)), pre_a=float(np.sqrt(b)),
                           sv_gap=float(sig[rank-1]-sig[rank]), candidate_gap=float(max(a,b)-phi),
                           delta=float(gap), margin=float(margin), pre_pass=bool(before),
                           post_pass=num.passes(report), **report))
        if i < 2:
            if not i:
                endpoints = {"svd": candidate}
            else:
                endpoints["weighted"] = candidate
        if i-1 not in DEPTHS:
            continue
        exact = num._select(options.values(), "integer")
        legacy = num._select(options.values(), "legacy")
        if i == 16:
            standard = legacy
        for arm in exact:
            item, z = exact[arm]
            _, _, key_p, key_a = options[z["hash"]]
            checkpoints.append(dict(depth=i-1, arm=arm, proposals=i+1, distinct=len(options),
                 lower_estimate=max(r["phi"] for r in tested), kp=key_p, ka=key_a, denominator=den,
                 exact_pass=num.passes(z), legacy_pass=num.passes(legacy[arm][1]),
                 exact_hash=z["hash"], legacy_hash=legacy[arm][1]["hash"],
                 p=z["p"], a=z["a"], cumulative_audit_s=time.perf_counter()-start))
    result = dict(proposals=tested, choices=checkpoints)
    if certify:
        w = max(tested, key=lambda r: r["phi"])["w"]
        result["certificate"] = lower_bound(total, n, t, x, w)
        recheck(total, n, t, x, result["certificate"])
    return standard, endpoints, result
