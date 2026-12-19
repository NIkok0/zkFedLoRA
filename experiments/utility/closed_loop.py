"""P3.2.4: independent rank-4 training, atomic rejection across both projections."""
import csv
import json
import multiprocessing as mp
from pathlib import Path
import sys

import numpy as np

from analyze import save
from constrained import BASE, search, residual
from spectrum import sketches

GROUPS = ('factor', 'balanced', 'full', 'refresh', 'frozen', 'hybrid', 'rebalance')
LAYERS = ('out_proj', 'v_proj')
ROUNDS = 8
HEADER = ['seed','group','round','accepted','initial_nll','exact_nll','nll','ppl','kl',
          'out_sq','v_sq','out_min_rank','v_min_rank','out_choice','v_choice',
          'out_refresh','v_refresh','start_id','end_id']


def refresh(group, layer, number):
    return group not in GROUPS[:2] and (number == 1 or group in ('full','refresh')
            or (group in ('hybrid', 'rebalance') and layer == 'out_proj'))


def min_rank(target, limit):
    s = np.linalg.svd(target, compute_uv=False)
    return int(np.sum(np.cumsum(s[::-1]**2) > limit**2))


def state_id(state):
    import hashlib
    h = hashlib.sha256()
    for k in LAYERS:
        for x in (state[k].b, state[k].a):
            h.update(np.asarray(x.rows, dtype='<i8').tobytes())
    return h.hexdigest()[:32]


def balance(b, a):
    # Recover the balanced factors of the same real product via a small core.
    qb, rb = np.linalg.qr(b)
    qa, ra = np.linalg.qr(a.T)
    u, s, vt = np.linalg.svd(rb @ ra.T, full_matrices=False)
    return (qb @ u)*np.sqrt(s), np.sqrt(s)[:, None]*(vt @ qa.T)


def truncate(target, rank):
    from zkfedlora.aggregation_error_bench import quantized_factors
    from zkfedlora.tinystories_federated_bench import adapter_from_json
    u, s, vt = np.linalg.svd(target, full_matrices=False)
    scale = np.sqrt(s[:rank])
    return adapter_from_json(quantized_factors(u[:, :rank]*scale, scale[:, None]*vt[:rank]), rank=rank)


def choose(group, clients, target, proxy):
    from run import aggregate, weighted_factors, product, DENOMINATOR, THRESHOLD
    from zkfedlora.aggregation_error_bench import gram_squared, quantized_factors
    from zkfedlora.tinystories_federated_bench import adapter_from_json
    if group in GROUPS[:2]:
        candidate, sq, _ = aggregate(group, clients)
        return candidate, sq, group
    if clients[0].a.shape[0] == 4:
        options = {m: aggregate(m, clients)[0] for m in ('factor','balanced','aligned')}
    else:
        # Returning from rank 8: no rank-4 factor reference for alignment.
        options = {'balanced': truncate(target, 4)}
    def factors(t, c):
        b, a = weighted_factors(t, c)
        if group == 'post':
            b, a = (np.floor(x*65536+0.5)/65536 for x in (b, a))
            return balance(b, a)
        return balance(b, a) if group == 'rebalance' else (b, a)

    def fit(t, c):
        b, a = factors(t, c)
        return (np.floor(b*65536+0.5)/65536) @ (np.floor(a*65536+0.5)/65536)

    menu = [(k, product(a)) for k, a in options.items()] + [('fit', fit(target, proxy))]
    result = search(target, proxy, menu, fit, DENOMINATOR, THRESHOLD)
    if result is None:
        # Use the ordinary SVD residual only as a diagnostic, never apply it.
        candidate = options['balanced']
        return candidate, residual(product(candidate)-target, DENOMINATOR), 'rejected'
    _, name, sq, w = result
    if name in options:
        candidate = options[name]
    else:
        c = proxy
        if name != 'fit':
            alpha = next(v for v in np.logspace(-7, 3, 81) if f'{v:.12g}' == name)
            c = proxy + alpha*(np.eye(len(proxy))*np.trace(proxy)/len(proxy))
        candidate = adapter_from_json(quantized_factors(*factors(target, c)))
    np.testing.assert_array_equal(product(candidate), w)
    if sq != gram_squared(clients, candidate, (1,)*len(clients)):
        raise ValueError('integer residual mismatch')
    return candidate, sq, name


def worker(job):
    from run import (joint_initial, joint_terminals, product, hidden, reference, effects,
                     DENOMINATOR, THRESHOLD)
    seed, group = job
    model, proj, bases, draws, cal, test, out = CONTEXT
    state = joint_initial(seed)
    proxy = {}
    initial = reference(model, hidden(model, proj, {k:product(a) for k,a in state.items()}, test), test)[2]
    rows = []
    last = initial
    for number in range(1, ROUNDS+1):
        start = state_id(state)
        clients = joint_terminals(model, proj, bases, state, draws[seed], number)
        exact = {k: np.mean(list(map(product, xs)), axis=0) for k,xs in clients.items()}
        updates = [refresh(group, k, number) for k in LAYERS]
        if any(updates):
            hidden(model, proj, exact, cal)
            for k, update in zip(LAYERS, updates):
                if update:
                    x = proj[k].input.flatten(0, 1).numpy()
                    c = x.T @ x / len(x)
                    proxy[k] = c if group == 'full' else dict(sketches(c))['low8']
        ranks = [min_rank(exact[k], np.sqrt(THRESHOLD)/DENOMINATOR) for k in LAYERS]
        choices = [choose(group, clients[k], exact[k], proxy.get(k)) for k in LAYERS]
        adapters, squares, names = zip(*choices)
        accepted = max(squares) <= THRESHOLD
        if accepted:
            state = dict(zip(LAYERS, adapters))
        h = hidden(model, proj, exact, test)
        ref = reference(model, h, test)
        actual = hidden(model, proj, {k:product(a) for k,a in state.items()}, test)
        kl, delta = effects(model, actual-h, ref)
        nll = ref[2]+delta
        if not accepted:
            np.testing.assert_allclose(nll, last, rtol=0, atol=1e-12)
        if not np.isfinite([kl, nll]).all() or kl < 0:
            raise ArithmeticError(job)
        rows.append((seed, group, number, int(accepted), initial, ref[2], nll, np.exp(nll), kl,
                     *squares, *ranks, *names, *map(int, updates), start, state_id(state)))
        last = nll
        del ref
    print(seed, group, sum(r[3] for r in rows), nll, flush=True)
    return rows


def windows(path, source, out):
    from transformers import AutoTokenizer
    from zkfedlora.tinystories_alignment_long_horizon import digest_window
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    stories = (path/'TinyStoriesV2-GPT4-valid.txt').read_text(encoding='utf-8').split('<|endoftext|>')
    with (BASE/'fresh_windows.csv').open() as f:
        fresh = list(csv.DictReader(f))
    with (source/'data_windows.csv').open() as f:
        previous = list(csv.DictReader(f)) + fresh
    used = {int(r['dataset_row']) for r in previous}
    seen = {r['window_sha256'] for r in previous}
    def tokens(i):
        return tokenizer.encode(stories[i].strip(), add_special_tokens=False)[:9]
    cal, test, manifest = [], [], []
    for r in fresh:
        if r['split'] == 'A' and int(r['slot']) < 64:
            ids = tokens(int(r['dataset_row']))
            if digest_window(ids) != r['window_sha256']:
                raise ValueError(r)
            cal.append(ids)
    for i in np.random.default_rng(32401).permutation(len(stories)):
        if i in used:
            continue
        ids = tokens(i)
        d = digest_window(ids)
        if len(ids) == 9 and d not in seen:
            seen.add(d)
            test.append(ids)
            manifest.append((i, d))
        if len(test) == 64:
            break
    if len(test) != 64 or len(cal) != 64:
        raise ValueError('missing windows')
    save(out, 'loop_windows.csv', ['dataset_row','window_sha256'], manifest)
    return cal, test


def run(root, out, workers):
    global CONTEXT
    import torch
    from run import SOURCE, joint_inputs
    path = root/'tiny-stories-1m'
    model, proj, bases, draws, _, meta = joint_inputs(path, path/'TinyStoriesV2-GPT4-valid.txt', SOURCE, 1)
    cfg = json.loads((BASE/'config.json').read_text())
    if meta['source_windows_sha256'] != cfg['manifest'] or model.lm_head.bias is not None:
        raise ValueError('unexpected inputs')
    out.mkdir()
    cal, test = windows(path, SOURCE, out)
    CONTEXT = model, proj, bases, draws, torch.tensor(cal), torch.tensor(test), out
    jobs = [(seed,g) for seed in cfg['seeds'] for g in GROUPS]
    with mp.get_context('fork').Pool(workers) as pool:
        rows = pool.map(worker, jobs, chunksize=1)
    save(out, 'loop.csv', HEADER, (r for batch in rows for r in batch))


if __name__ == '__main__':
    run(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
