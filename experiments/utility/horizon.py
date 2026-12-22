"""P3.2.5 independent 32-round replication and factor diagnostics."""
import csv
import multiprocessing as mp
from pathlib import Path
import sys

import numpy as np

from analyze import save
from constrained import BASE, residual
from closed_loop import LAYERS, choose, min_rank, state_id, truncate
from spectrum import sketches

SEEDS = tuple(range(32501, 32513))
GROUPS = ('balanced', 'hybrid', 'rebalance', 'post', 'adaptive')
CHECKS = (16, 32)
HEADER = ['seed','group','round','accepted','start','end','out_sq','v_sq','out_min','v_min',
          'out_rank','v_rank','out_lift','v_lift','out_b','out_a','out_cond_b','out_cond_a',
          'v_b','v_a','v_cond_b','v_cond_a','kl','nll','exact_nll']


def windows(path, out, *, seeds=SEEDS, split=32500, exclude=(), offset=0, clients=(7,9,11,13)):
    from transformers import AutoTokenizer
    from zkfedlora.tinystories_alignment_long_horizon import digest_window
    from run import SOURCE
    used, seen = set(), set()
    for file in (SOURCE/'data_windows.csv', BASE/'fresh_windows.csv', BASE/'loop_windows.csv', *exclude):
        with file.open() as f:
            for r in csv.DictReader(f):
                used.add(int(r['dataset_row']))
                seen.add(r['window_sha256'])
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    stories = (path/'TinyStoriesV2-GPT4-valid.txt').read_text(encoding='utf8').split('<|endoftext|>')
    order = iter(np.random.default_rng(split).permutation(len(stories)))
    rows = []
    def batch(seed, client):
        result = []
        for i in order:
            if i in used:
                continue
            ids = tokenizer.encode(stories[i].strip(), add_special_tokens=False)[offset:offset+9]
            d = digest_window(ids)
            if len(ids) != 9 or d in seen:
                continue
            seen.add(d)
            rows.append((seed, client, len(result), i, d))
            result.append(ids)
            if len(result) == 64:
                return result
        raise ValueError('not enough windows')
    cal, test = batch(0, 'cal'), batch(0, 'test')
    draws = {s:{i:batch(s,i) for i in clients} for s in seeds}
    save(out, 'horizon_windows.csv', ['seed','client','slot','dataset_row','window_sha256'], rows)
    return draws, cal, test


def diagnostics(b, a):
    return np.linalg.norm(b), np.linalg.norm(a), np.linalg.cond(b), np.linalg.cond(a)


def worker(job, policy=None, audit=None, solver=None):
    import torch
    from run import (joint_initial, joint_terminals, product, float_factors, hidden, reference,
                     effects, DENOMINATOR, THRESHOLD)
    from zkfedlora.aggregation_error_bench import gram_squared
    seed, group = job
    model, proj, bases, draws, cal, test, out = CONTEXT
    state = joint_initial(seed)
    proxy, rows = {}, []
    for n in range(1, 33):
        start = state_id(state)
        for k,p in proj.items():
            rank = state[k].a.shape[0]
            if p.a.shape[0] != rank:
                p.a = torch.nn.Parameter(p.a.new_zeros(rank, 64))
                p.b = torch.nn.Parameter(p.b.new_zeros(64, rank))
        if audit:
            audit.begin(state)
        clients = joint_terminals(model, proj, bases, state, draws[seed], n)
        if audit:
            audit.trained(clients)
        exact = {k:np.mean(list(map(product,xs)),axis=0) for k,xs in clients.items()}
        if group != 'balanced':
            hidden(model, proj, exact, cal)
            for k in LAYERS:
                if n == 1 or k == 'out_proj':
                    x = proj[k].input.flatten(0, 1).numpy()
                    proxy[k] = dict(sketches(x.T@x/len(x)))['low8']
        pending, squares, lifts = {}, [], []
        floors = [min_rank(exact[k], np.sqrt(THRESHOLD)/DENOMINATOR) for k in LAYERS]
        for k, floor in zip(LAYERS, floors):
            t = exact[k]
            if solver is not None:
                candidate, sq, lift = solver(k,t,proxy[k])
            else:
                if floor > 4:
                    candidate = truncate(t, 4)
                    sq = residual(product(candidate)-t, DENOMINATOR)
                else:
                    mode = 'rebalance' if group in ('adaptive','fixed') or policy is not None else group
                    candidate, sq, _ = choose(mode, clients[k], t, proxy.get(k))
                lift = (group == 'adaptive' or policy is not None) and sq > THRESHOLD
                if lift:
                    candidate = truncate(t, 8) if policy is None else policy.candidate(t)
                    sq = residual(product(candidate)-t, DENOMINATOR)
                if audit:
                    candidate, sq, lift = audit.check(k, t, proxy[k], candidate, sq, lift)
            if sq != gram_squared(clients[k], candidate, (1,)*4):
                raise ValueError('residual mismatch')
            pending[k] = candidate
            squares.append(sq)
            lifts.append(int(lift))
        accepted = max(squares) <= THRESHOLD
        if policy is not None:
            accepted = policy.allow(accepted, lifts)
        if audit:
            accepted = audit.finish(n, pending, accepted)
        if accepted:
            state = pending
        metrics = ('','','')
        if n in CHECKS:
            h = hidden(model, proj, exact, test)
            ref = reference(model, h, test)
            alt = hidden(model, proj, {k:product(a) for k,a in state.items()}, test)
            kl, delta = effects(model, alt-h, ref)
            metrics = kl, ref[2]+delta, ref[2]
            del ref
        rows.append((seed,group,n,int(accepted),start,state_id(state),*squares,*floors,
                     *(state[k].a.shape[0] for k in LAYERS), *lifts,
                     *(v for k in LAYERS for v in diagnostics(*float_factors(state[k]))), *metrics))
    if audit:
        rows = [(*r,*v) for r,v in zip(rows,audit.logs,strict=True)]
    save(out, f'{seed}-{group}.csv', HEADER if not audit else HEADER+audit.fields, rows)
    print(seed,group,sum(r[3] for r in rows),rows[-1][HEADER.index('nll')],flush=True)
    return rows


def run(root, out, workers):
    global CONTEXT
    import torch
    from run import SOURCE, joint_inputs
    path = root/'tiny-stories-1m'
    model, proj, bases, _, _, _ = joint_inputs(path, path/'TinyStoriesV2-GPT4-valid.txt', SOURCE, 1)
    out.mkdir()
    draws, cal, test = windows(path, out)
    CONTEXT = model, proj, bases, draws, torch.tensor(cal), torch.tensor(test), out
    jobs = [(s,g) for s in SEEDS for g in GROUPS]
    with mp.get_context('fork').Pool(workers) as pool:
        batches = pool.map(worker, jobs, chunksize=1)
    save(out, 'horizon.csv', HEADER, (row for batch in batches for row in batch))


if __name__ == '__main__':
    run(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
