"""P3.2.2: compare trace-preserving spectral approximations under one budget."""
import csv
from pathlib import Path
import sys

import numpy as np

from analyze import save
from constrained import BASE, search, trajectory

RANKS = (1, 2, 4, 8, 16)
MODES = ('diagonal', *(f'low{k}' for k in RANKS), 'full')


def sketches(c):
    yield 'diagonal', np.diag(c.diagonal())
    values, q = np.linalg.eigh(c)
    for k in RANKS:
        tail = values[:-k].mean()
        yield f'low{k}', tail*np.eye(len(c)) + (q[:, -k:] * (values[-k:]-tail)) @ q[:, -k:].T
    yield 'full', c


def energy(key, c):
    vals = np.linalg.eigvalsh(c)[::-1]
    return (*key, *(vals[:k].sum()/vals.sum() for k in RANKS))


def save_energy(out, rows):
    save(out, 'energy.csv', ['seed', 'round', 'layer', *(f'top{k}' for k in RANKS)], rows)


def run(root, out):
    from run import weighted, DENOMINATOR, THRESHOLD
    with (BASE/'constrained.csv').open() as f:
        prev = {(int(r['seed']), int(r['round']), r['layer']): r for r in csv.DictReader(f)}
    out.mkdir()
    energies = []
    with (out/'spectrum.csv').open('x', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['seed', 'round', 'layer', 'mode', 'choice', 'squared_integer',
                         'frobenius', 'proxy', 'activation', 'kl', 'delta_nll', 'abs_delta_nll'])
        for key, floor, t, c, originals, evaluate in trajectory(root):
            energies.append(energy(key, c))
            old = prev.pop(key)
            if floor > np.sqrt(THRESHOLD)/DENOMINATOR:
                if old['choice'] != 'infeasible':
                    raise ValueError(key)
                for mode in MODES:
                    writer.writerow([*key, mode, 'infeasible'] + ['']*7)
                continue
            for mode, proxy in sketches(c):
                # Only the three activation-independent baselines are shared.
                menu = originals[:3] + [('fit', weighted(t, proxy))]
                score, name, sq, w = search(t, proxy, menu, weighted, DENOMINATOR, THRESHOLD)
                e = w - t
                actual = float((e * (c @ e)).sum())
                kl, delta = evaluate(w)
                if mode == 'full':
                    np.testing.assert_allclose([actual, kl, delta],
                        [float(old[m]) for m in ('activation', 'kl', 'delta_nll')],
                        rtol=1e-9, atol=1e-15)
                    if sq != int(old['squared_integer']):
                        raise ValueError(key)
                writer.writerow([*key, mode, name, sq, np.sqrt(sq)/DENOMINATOR,
                                 score, actual, kl, delta, abs(delta)])
            f.flush()
    if prev:
        raise ValueError('missing historical panels')
    save_energy(out, energies)


if __name__ == '__main__':
    run(Path(sys.argv[1]), Path(sys.argv[2]))
