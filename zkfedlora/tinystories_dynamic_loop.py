"""Fixed-budget Q16 rank selection on the existing eight-round TinyStories split."""
import hashlib
import json
import sys
from pathlib import Path

from .aggregation_error_bench import candidate_for, gram_squared
from .phase5_bench import append_csv
from .tinystories_aggregation_loop import CLIENTS, THRESHOLD, WEIGHTS, error_squared, weight_sum
from .tinystories_federated_bench import adapter_from_json, encoded, read_json
from .tinystories_joint_projection import LAYERS, joint_initial, joint_inputs, joint_nll, joint_terminals
from .tinystories_svd_chain import ROOT, SEED


def choose(clients, ranks):
    m = weight_sum(clients)
    for k in ranks:
        out = adapter_from_json(candidate_for(m, WEIGHTS, k), rank=k)
        sse = error_squared(m, out)
        if sse != gram_squared(clients, out, WEIGHTS):
            raise ValueError("dense/Gram mismatch")
        if sse <= THRESHOLD or len(ranks) == 1:
            return out, sse
    raise ValueError("no feasible output in search range")


def digest(adapters):
    return hashlib.sha256(json.dumps({n: encoded(a) for n, a in adapters.items()},
                                     sort_keys=True).encode()).hexdigest()


def train(root, work, modes, gate=None, observer=None):
    folder = root/"tiny-stories-1m"
    cache = {}

    def load(r):
        if r not in cache:
            cache[r] = joint_inputs(folder, folder/"TinyStoriesV2-GPT4-valid.txt",
                                    ROOT/"results/tinystories_alignment_long_horizon", 2,
                                    ranks=dict(v_proj=r, out_proj=4))
        return cache[r]

    for mode in modes:
        r = 8 if mode == "fixed8" else 4
        model, projections, _, draws, heldout, _ = load(r)
        adapters = joint_initial(SEED, projections)
        initial = joint_nll(model, projections, adapters, heldout)
        for i in range(1, 9):
            model, projections, bases = load(r)[:3]
            start = digest(adapters)
            terminals = joint_terminals(model, projections, bases, adapters, draws[SEED], i,
                                        observe=observer(i, bases) if observer else None)
            out, out_err = choose(terminals["out_proj"], [4])
            value, err = choose(terminals["v_proj"], [r] if mode.startswith("fixed") else range(2, 17))
            k = value.a.shape[0]
            selected = dict(out_proj=out, v_proj=value)
            if mode == "zk":
                if gate is None:
                    raise ValueError("proof gate required")
                gate(i, terminals, selected)
            adapters = selected
            loss = joint_nll(*load(k)[:2], adapters, heldout)
            # Four unicast uploads and downloads, both factors of both projections, int32.
            row = dict(seed=SEED, mode=mode, round=i, input_rank=r, output_rank=k, initial_nll=initial,
                       heldout_nll=loss, v_sse=err, out_sse=out_err, threshold=THRESHOLD,
                       v_pass=int(err <= THRESHOLD), both_pass=int(max(err, out_err) <= THRESHOLD),
                       adapter_bytes=len(CLIENTS)*128*4*(4+r+4+k), start=start, end=digest(adapters))
            append_csv(work/f"{mode}.csv", [row])
            print(mode, i, r, k, loss, flush=True)
            r = k


if __name__ == "__main__":
    train(*map(Path, sys.argv[1:]), ("fixed4", "fixed8", "dynamic"))
