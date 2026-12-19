"""P3.2.3: fresh held-out windows, calibration size, frozen and random axes."""
import csv
import json
import multiprocessing as mp
from pathlib import Path
import sys

import numpy as np

from analyze import METHODS, panels, save
from constrained import BASE, search, residual
from spectrum import sketches

SIZES = (8, 16, 32, 64, 128)
SPLITS = ('A', 'B', 'C')
MODES = ('low1', 'low4', 'low8', 'full')
SPLIT_SEED = 32301


def windows(dataset, source, tokenizer, out):
    from zkfedlora.tinystories_alignment_long_horizon import digest_window
    with (source/'data_windows.csv').open() as f:
        old = list(csv.DictReader(f))
    skip = {int(r['dataset_row']) for r in old}
    seen = {r['window_sha256'] for r in old}
    stories = dataset.read_text(encoding='utf-8').split('<|endoftext|>')
    rows, data = [], []
    for i in np.random.default_rng(SPLIT_SEED).permutation(len(stories)):
        if i in skip:
            continue
        ids = tokenizer.encode(stories[i].strip(), add_special_tokens=False)[:9]
        digest = digest_window(ids)
        if len(ids) != 9 or digest in seen:
            continue
        seen.add(digest)
        j = len(data)
        rows.append((SPLITS[j//128] if j < 384 else 'test', j % 128, i, digest))
        data.append(ids)
        if len(data) == 448:
            break
    if len(data) != 448:
        raise ValueError('too few unique windows')
    save(out, 'fresh_windows.csv', ['split', 'slot', 'dataset_row', 'window_sha256'], rows)
    return np.asarray(data)


def random_axes(c, rng):
    q = np.linalg.qr(rng.normal(size=c.shape))[0]
    return q @ c @ q.T


def conditions(x, number, frozen, rng):
    for i, split in enumerate(SPLITS):
        for size in SIZES:
            z = x[i, :size].reshape(-1, x.shape[-1])
            c = z.T @ z / len(z)
            approx = dict(sketches(c))
            for mode in MODES:
                if mode == 'low4' and size != 64:
                    continue
                proxy = approx[mode]
                yield split, size, mode, 'fresh', proxy
                if size == 64:
                    if number == 1:
                        frozen[split, mode] = proxy
                    else:
                        yield split, size, mode, 'frozen', frozen[split, mode]
                    if mode != 'full':
                        yield split, size, mode, 'random', random_axes(proxy, rng)


def worker(seed):
    from run import (joint_initial, joint_terminals, product, hidden, reference, effects,
                     LAYERS, RANK, aggregate, weighted, DENOMINATOR, THRESHOLD)
    model, proj, bases, draws, cal, test, old, out = CONTEXT
    state = joint_initial(seed)
    frozen = {k: {} for k in LAYERS}
    rows = []
    for number in (1, 2):
        clients = joint_terminals(model, proj, bases, state, draws[seed], number)
        exact = {k: np.mean(list(map(product, xs)), axis=0) for k, xs in clients.items()}
        hidden(model, proj, exact, cal)
        xs = {k: p.input.numpy().reshape(3, 128, 8, -1) for k, p in proj.items()}
        h = hidden(model, proj, exact, test)
        ref = reference(model, h, test)
        for i, layer in enumerate(LAYERS):
            key = seed, number, layer
            t = exact[layer]
            rng = np.random.default_rng([SPLIT_SEED, seed, number, i])
            options = [(m, product(aggregate(m, clients[layer])[0])) for m in METHODS[:3]]
            for m, w in options:
                np.testing.assert_allclose(np.linalg.norm(t-w), old[key][m]['frobenius'], rtol=1e-10)
            variants = list(conditions(xs[layer], number, frozen[layer], rng))
            floor = np.linalg.norm(np.linalg.svd(t, compute_uv=False)[RANK:])
            if floor**2 * DENOMINATOR**2 > THRESHOLD:
                if any(old[key][m]['within_bound'] for m in METHODS):
                    raise ValueError(key)
                continue
            cache = {}
            def record(split, size, mode, policy, name, sq, w):
                if sq > THRESHOLD or np.linalg.matrix_rank(w, tol=1e-12) > RANK:
                    raise ValueError(key)
                token = w.tobytes()
                if token not in cache:
                    alt = hidden(model, proj, {**exact, layer:w}, test)
                    cache[token] = effects(model, alt-h, ref)
                kl, delta = cache[token]
                rows.append((*key, split, size, mode, policy, name, sq, ref[2], kl, delta))
            m, w = min(options, key=lambda a: np.linalg.norm(a[1]-t))
            if m != min(METHODS, key=lambda a: old[key][a]['frobenius']):
                raise ValueError('historical baseline changed')
            record('-', 0, 'base', 'base', m, residual(w-t, DENOMINATOR), w)
            for split, size, mode, policy, proxy in variants:
                menu = options + [('fit', weighted(t, proxy))]
                _, name, sq, w = search(t, proxy, menu, weighted, DENOMINATOR, THRESHOLD)
                record(split, size, mode, policy, name, sq, w)
            print(*key, len(cache), flush=True)
        del ref
        state = {k: aggregate('factor', v)[0] for k, v in clients.items()}
    return rows


def run(root, out, workers):
    global CONTEXT
    import torch
    from transformers import AutoTokenizer
    from run import SOURCE, joint_inputs
    path = root/'tiny-stories-1m'
    dataset = path/'TinyStoriesV2-GPT4-valid.txt'
    model, proj, bases, draws, _, meta = joint_inputs(path, dataset, SOURCE, 1)
    cfg = json.loads((BASE/'config.json').read_text())
    if meta['source_windows_sha256'] != cfg['manifest'] or model.lm_head.bias is not None:
        raise ValueError('unexpected model or windows')
    out.mkdir()
    ids = torch.tensor(windows(dataset, SOURCE, AutoTokenizer.from_pretrained(path), out))
    CONTEXT = model, proj, bases, draws, ids[:384], ids[384:], panels(BASE), out
    with mp.get_context('fork').Pool(workers) as pool:
        batches = pool.map(worker, cfg['seeds'], chunksize=1)
    save(out, 'generalize.csv', ['seed','round','layer','split','size','mode','policy',
         'choice','squared_integer','exact_nll','kl','delta_nll'],
         (r for batch in batches for r in batch))


if __name__ == '__main__':
    run(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
