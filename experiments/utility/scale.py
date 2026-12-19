"""P3.2.6: single-round interventions with exactly invariant Q16 products."""
import csv
import multiprocessing as mp
from pathlib import Path
import sys

import numpy as np

from analyze import save
from closed_loop import LAYERS, balance, state_id
from constrained import BASE
from horizon import SEEDS, windows

PACKETS = (1, 9, 17, 25)
SCALES = (1., .25, .5, 2., 4.)
HEADER = ['seed','round','layer','scale','anchor_shift','product_shift','loss_shift',
          'grad_a','grad_b','step1_move','step2_move','mean_move','floor4','sq','accepted']


def anchor(b, a):
    # Both sides divisible by four in Q16, so inverse dyadic scalings are exact.
    return tuple(np.floor(x*16384+.5)/16384 for x in balance(b, a))


def scaled(b, a, s):
    from zkfedlora.aggregation_error_bench import quantized_factors
    from zkfedlora.tinystories_federated_bench import adapter_from_json
    return adapter_from_json(quantized_factors(b*s, a/s))


def worker(seed):
    from run import joint_initial, joint_terminals, aggregate, float_factors, product, THRESHOLD
    model, proj, bases, draws, history, out = CONTEXT
    state = joint_initial(seed)
    rows = []
    for n in range(1, max(PACKETS)+1):
        if state_id(state) != history[seed,n]:
            raise ValueError('historical state mismatch')
        if n in PACKETS:
            for layer in LAYERS:
                b, a = anchor(*float_factors(state[layer]))
                initial = scaled(b, a, 1.)
                expected = initial.b.matmul(initial.a)
                start = product(initial)
                shift = np.linalg.norm(start-product(state[layer]))
                for s in SCALES:
                    adapter = scaled(b, a, s)
                    if adapter.b.matmul(adapter.a) != expected:
                        raise ValueError('Q16 product mismatch')
                    records = []
                    def observe(k, client, step, loss, prior, x, g, result):
                        if k == layer and step == 0:
                            p = proj[k]
                            records.append((loss, p.a.grad.norm().item(), p.b.grad.norm().item(),
                                            np.linalg.norm(product(result.updated)-start)))
                    terms = joint_terminals(model, proj, bases, {**state, layer:adapter},
                                            draws[seed], n, observe)[layer]
                    batch = np.asarray(records)
                    if s == 1:
                        control = batch
                    np.testing.assert_allclose(batch[:,:3], control[:,:3]*[1,s,1/s],
                                               atol=1e-12, rtol=1e-10)
                    end = np.array([product(t) for t in terms])
                    target = end.mean(0)
                    floor = np.linalg.norm(np.linalg.svd(target, compute_uv=False)[4:])
                    _, sq, _ = aggregate('balanced', terms)
                    rows.append((seed,n,layer,s,shift,np.linalg.norm(start-product(adapter)),
                                 np.max(abs(batch[:,0]-control[:,0])), *batch.mean(0)[1:],
                                 np.linalg.norm(end-start,axis=(1,2)).mean(),
                                 np.linalg.norm(target-start),floor,sq,int(sq<=THRESHOLD)))
        if n < max(PACKETS):
            clients = joint_terminals(model, proj, bases, state, draws[seed], n)
            opts = {k:aggregate('balanced', v) for k,v in clients.items()}
            if all(v[1] <= THRESHOLD for v in opts.values()):
                state = {k:v[0] for k,v in opts.items()}
    print(seed, len(rows), flush=True)
    save(out, f'scale-{seed}.csv', HEADER, rows)
    return rows


def setup(root, out):
    from run import SOURCE, joint_inputs
    path = root/'tiny-stories-1m'
    model, proj, bases, _, _, _ = joint_inputs(path, path/'TinyStoriesV2-GPT4-valid.txt', SOURCE, 1)
    out.mkdir()
    draws, cal, test = windows(path, out)
    if (out/'horizon_windows.csv').read_bytes() != (BASE/'horizon_windows.csv').read_bytes():
        raise ValueError('window mismatch')
    return model, proj, bases, draws, cal, test


def run(root, out, workers):
    global CONTEXT
    model, proj, bases, draws, _, _ = setup(root, out)
    with (BASE/'horizon.csv').open() as f:
        history = {(int(r['seed']),int(r['round'])):r['start'] for r in csv.DictReader(f)
                   if r['group']=='balanced'}
    CONTEXT = model, proj, bases, draws, history, out
    with mp.get_context('fork').Pool(workers) as pool:
        batches = pool.map(worker, SEEDS, chunksize=1)
    save(out, 'scale.csv', HEADER, (r for batch in batches for r in batch))


if __name__ == '__main__':
    run(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
