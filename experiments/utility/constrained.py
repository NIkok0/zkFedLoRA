"""P3.2.1: constrained Q16 search on the paired P3.1 trajectory."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

from analyze import METHODS, panels

BASE = Path(__file__).resolve().parents[1] / 'results/utility'


def residual(error, denominator):
    z = error * denominator
    if not (np.all(np.abs(z) < 2**53) and np.array_equal(z, np.rint(z))):
        raise ValueError('not an exact fixed-point residual')
    return sum(x*x for x in map(int, z.flat))


def search(target, c, originals, fit, denominator, threshold):
    # Check after quantization. Quantized norms need not vary monotonically.
    ridge = np.eye(len(c)) * np.trace(c) / len(c)
    def options():
        yield from originals
        for alpha in np.logspace(-7, 3, 81):
            yield f'{alpha:.12g}', fit(target, c + alpha * ridge)
    best = None
    for name, w in options():
        e = w - target
        sq = residual(e, denominator)
        if sq > threshold:
            continue
        score = float((e * (c @ e)).sum())
        if best is None or score < best[0]:
            best = (score, name, sq, w)
    return best


def trajectory(root):
    import torch
    from run import (SOURCE, joint_inputs, joint_initial, joint_terminals, product, hidden,
                     covariance, reference, effects, aggregate, candidates, RANK,
                     LAYERS)
    from itertools import islice
    cfg = json.loads((BASE / 'config.json').read_text())
    previous = panels(BASE)
    path = root / 'tiny-stories-1m'
    model, proj, bases, draws, held, meta = joint_inputs(
        path, path / 'TinyStoriesV2-GPT4-valid.txt', SOURCE, 1)
    if meta['source_windows_sha256'] != cfg['manifest'] or model.lm_head.bias is not None:
        raise ValueError('unexpected model or windows')
    cal, test = [torch.tensor(np.asarray(held)[cfg[s + '_slots']], dtype=torch.long)
                 for s in ('calibration', 'test')]
    for seed in cfg['seeds']:
        state = joint_initial(seed)
        for number in range(1, cfg['rounds'] + 1):
            clients = joint_terminals(model, proj, bases, state, draws[seed], number)
            exact = {k: np.mean(list(map(product, xs)), axis=0) for k, xs in clients.items()}
            hidden(model, proj, exact, cal)
            stats = {k: covariance(p.input.flatten(0, 1).numpy()) for k, p in proj.items()}
            h = hidden(model, proj, exact, test)
            ref = reference(model, h, test)
            for layer in LAYERS:
                key = seed, number, layer
                old = previous[key]
                t, covs = exact[layer], stats[layer]
                c = covs['activation']
                floor = np.linalg.norm(np.linalg.svd(t, compute_uv=False)[RANK:])
                originals = list(islice(candidates(t, clients[layer], covs, None), len(METHODS)))
                for name, w in originals:
                    e = w - t
                    np.testing.assert_allclose([np.linalg.norm(e), (e * (c @ e)).sum(), ref[2]],
                        [old[name][k] for k in ('frobenius', 'activation', 'exact_nll')],
                        rtol=1e-9, atol=1e-15)
                # Consume this evaluator before advancing the shared model.
                def evaluate(w):
                    if np.linalg.matrix_rank(w, tol=1e-12) > RANK:
                        raise ValueError('rank exceeded')
                    alt = hidden(model, proj, {**exact, layer: w}, test)
                    kl, delta = effects(model, alt-h, ref)
                    if not np.isfinite([kl, delta]).all() or kl < -1e-15:
                        raise ArithmeticError(key)
                    return kl, delta

                yield key, floor, t, c, originals, evaluate
            del ref
            print(seed, number, flush=True)
            state = {k: aggregate('factor', xs)[0] for k, xs in clients.items()}


def run(root, out):
    from run import weighted, DENOMINATOR, THRESHOLD
    out.mkdir()
    with (out / 'constrained.csv').open('x', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['seed', 'round', 'layer', 'rank_floor', 'choice', 'squared_integer',
                         'frobenius', 'activation', 'kl', 'delta_nll', 'abs_delta_nll'])
        for key, floor, t, c, originals, evaluate in trajectory(root):
            result = search(t, c, originals, weighted, DENOMINATOR, THRESHOLD)
            if result is None:
                if floor <= np.sqrt(THRESHOLD)/DENOMINATOR:
                    raise RuntimeError('search failed without a rank obstruction')
                writer.writerow([*key, floor, 'infeasible'] + ['']*6)
                continue
            score, name, sq, w = result
            kl, delta = evaluate(w)
            writer.writerow([*key, floor, name, sq, np.sqrt(sq)/DENOMINATOR,
                             score, kl, delta, abs(delta)])


if __name__ == '__main__':
    run(Path(sys.argv[1]), Path(sys.argv[2]))
