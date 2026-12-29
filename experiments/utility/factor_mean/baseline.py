"""Counterfactual factor mean on the frozen P3.3.2 trajectory. No proof generation."""
import argparse
import fcntl
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ablation"))
from numerics import ARMS, candidates, errors, factors, integer, passes, sha, sketch
from zkfedlora.tinystories_aggregation_loop import factor_average
from zkfedlora.tinystories_federated_bench import adapter_from_json

ARCHIVE = HERE.parents[1] / "results/utility/ablation"
SEEDS = range(33201, 33213)
SCHEDULE = (4, 11, 4, 11)
LAYERS = ("out_proj", "v_proj")
VERSION = "factor-mean-q16-half-up-v1"


def sources():
    import csv
    with (ARCHIVE / "windows.csv").open() as f:
        rows = [[int(s), int(c) if c.isdigit() else c, int(j), int(i), digest]
                for s, c, j, i, digest in list(csv.reader(f))[1:]]
    assert len(rows) == len({x[-1] for x in rows}) == len({x[-2] for x in rows}) == 1184
    manifest = sha(rows)
    for seed in SEEDS:
        src = json.loads((ARCHIVE / f"{seed}.json").read_text())
        assert src["seed"] == seed and src["manifest"] == manifest and src["complete"]
        assert src["checksum"] == sha(src["rows"]) and len(src["rows"]) == 4
        for j, row in enumerate(src["rows"], 1):
            assert (row["round"], row["n"], row["accepted"]) == (j, SCHEDULE[j-1], True)
            assert set(row["results"]) == set(ARMS) and set(row["metrics"]) == set(LAYERS)
            assert all(passes(row["results"]["adaptive"]["layers"][k]) for k in LAYERS)
        yield src


def score(clients, rank, total, metric):
    """Use integer products throughout. The unrounded means have denominator n²."""
    if not clients or any(a.a.shape != (rank, 64) or a.b.shape != (64, rank) for a in clients):
        raise ValueError("factor averaging requires a common active rank within a projection")
    n = len(clients)
    b = sum(np.asarray(a.b.rows, dtype=object) for a in clients)
    a = sum(np.asarray(a.a.rows, dtype=object) for a in clients)
    raw = errors(b @ a - n * total, n * n, *metric)
    encoded = factor_average(clients)
    candidate = adapter_from_json(encoded, rank=rank)
    result = errors(n * integer(candidate) - total, n, *metric)
    return candidate, dict(**result, rank=rank, hash=sha(encoded), pre_round=raw)


def resize(s, projections, ranks):
    for k, layer in projections.items():
        layer.a = s.torch.nn.Parameter(layer.a.new_zeros(ranks[k], 64))
        layer.b = s.torch.nn.Parameter(layer.b.new_zeros(64, ranks[k]))


def replay_round(s, model, projections, bases, state, draws, cal, test, old):
    n, j = old["n"], old["round"]
    ranks = {k: len(state[k].a.rows) for k in LAYERS}
    resize(s, projections, ranks)
    clients = s.joint_terminals(model, projections, bases, state, draws, j, participants=s.IDS[:n])
    assert all(len(clients[k]) == n for k in LAYERS)
    assert sha({k: list(map(factors, clients[k])) for k in LAYERS}) == old["binding"]
    exact = {k: np.mean(list(map(s.product, clients[k])), axis=0) for k in LAYERS}
    s.hidden(model, projections, exact, cal)
    pending, weights, layers = {}, {}, {}
    for k in LAYERS:
        t, x = sketch(projections[k].input.flatten(0, 1).numpy())
        assert sha([t, x.tolist()]) == old["metrics"][k]
        total = sum(map(integer, clients[k]))
        mean, layers[k] = score(clients[k], ranks[k], total, (t, x))
        weights[k] = s.product(mean)
        # Only the original adaptive choice may initialize the next round.
        for r in range(8, 13):
            options = candidates(exact[k], total, n, (t, x), r)
            if r == 8:
                for arm, (_, z) in options.items():
                    assert z == old["results"][arm]["layers"][k]
            adapter, z = options["dual"]
            if passes(z):
                assert z == old["results"]["adaptive"]["layers"][k]
                pending[k] = adapter
                break
        else:
            raise ValueError(f"adaptive replay diverged at round {j}, {k}")

    # The two projections are installed together only for this evaluation.
    h = s.hidden(model, projections, exact, test)
    ref = s.reference(model, h, test)
    assert math.isclose(ref[2], old["exact_nll"], rel_tol=0, abs_tol=1e-12)
    alt = s.hidden(model, projections, weights, test)
    kl, delta = s.effects(model, alt - h, ref)
    assert math.isfinite(kl) and kl >= -1e-12 and math.isfinite(delta)
    return pending, dict(round=j, n=n, binding=old["binding"], metrics=old["metrics"],
                         ranks=ranks, layers=layers, kl=kl, delta=delta, nll=ref[2]+delta)


def checkpoint(out, src, rows=None):
    """Atomic per-round checkpoint. The source checksum covers all original decisions."""
    path = out / f"factor-{src['seed']}.json"
    header = dict(version=VERSION, seed=src["seed"], source=src["checksum"], manifest=src["manifest"])
    if rows is None:
        if not path.exists():
            return []
        data = json.loads(path.read_text())
        assert data["header"] == header and data["checksum"] == sha([header, data["rows"]])
        assert 1 <= len(data["rows"]) <= len(SCHEDULE)
        ranks = dict.fromkeys(LAYERS, 8)
        for row, old in zip(data["rows"], src["rows"]):
            assert all(row[k] == old[k] for k in ("round", "n", "binding", "metrics"))
            assert row["ranks"] == ranks and set(row["layers"]) == set(LAYERS)
            assert all(row["layers"][k]["rank"] == ranks[k] for k in LAYERS)
            assert math.isclose(row["nll"], old["exact_nll"]+row["delta"], rel_tol=0, abs_tol=1e-12)
            assert math.isfinite(row["kl"]) and row["kl"] >= -1e-12
            ranks = {k: old["results"]["adaptive"]["layers"][k]["rank"] for k in LAYERS}
        return data["rows"]
    body = dict(header=header, rows=rows, checksum=sha([header, rows]))
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(body, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def replay(root, out, records):
    import study as s
    path = root / "tiny-stories-1m"
    model, proj, bases, *_ = s.joint_inputs(path, path / "TinyStoriesV2-GPT4-valid.txt",
                                           s.SOURCE, 1, ranks=dict.fromkeys(LAYERS, 8))
    assert model.lm_head.bias is None and tuple(s.LAYERS) == LAYERS
    cal, test, draws, manifest = s.windows(path)
    for src in records:
        assert manifest == src["manifest"]
        seed = src["seed"]
        rows = checkpoint(out, src)
        if len(rows) == 4:
            continue
        resize(s, proj, dict.fromkeys(LAYERS, 8))
        state = s.joint_initial(seed, proj)
        for j, old in enumerate(src["rows"], 1):
            state, row = replay_round(s, model, proj, bases, state, draws[seed], cal, test, old)
            if j <= len(rows):
                assert rows[j-1] == row
            else:
                rows.append(row)
                checkpoint(out, src, rows)
                print("saved", seed, j, flush=True)


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "run", "report"))
    parser.add_argument("--root", type=Path, help="parent of tiny-stories-1m (run only)")
    parser.add_argument("--out", type=Path, help="dedicated output directory")
    args = parser.parse_args()
    records = list(sources())
    if args.mode == "check":
        print("archive only:", len(records), "seeds,", sum(len(s["rows"]) for s in records), "rounds")
        return
    if not args.out or (args.mode == "run" and not args.root):
        parser.error("specify --out for run/report and --root for run")
    out = args.out.resolve()
    if args.mode == "run":
        out.mkdir(parents=True, exist_ok=True)
    marker = out / ".factor-mean"
    if not marker.exists():
        if args.mode != "run" or any(out.iterdir()):
            parser.error("use an empty directory or a previous factor-mean run")
        marker.write_text(VERSION + "\n")
    if marker.read_text().strip() != VERSION:
        parser.error("incompatible output directory")
    with marker.open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.mode == "run":
            replay(args.root, out, records)
        from factor_tables import report
        report(out, [(src, checkpoint(out, src)) for src in records])


if __name__ == "__main__":
    main()
