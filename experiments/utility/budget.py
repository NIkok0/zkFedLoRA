"""Rank-8 admission budget and trailing singular value contraction."""
import multiprocessing as mp
from pathlib import Path
import sys

import numpy as np

from analyze import save
from constrained import residual
from closed_loop import truncate
import horizon
from scale import setup

POLICIES = {'cap4': (0., 4), 'half': (.5, 32), 'strong': (.95, 32), 'strong_cap4': (.95, 4)}


def contract(s, limit, fraction):
    # Reduce only singular values 5..8. Values beyond 8 have already been discarded.
    room = np.sqrt(max(0., limit**2 - s[8:]@s[8:]))
    values = s[:8].copy()
    tail = np.linalg.norm(values[4:])
    if tail:
        values[4:] *= max(0., 1-fraction*room/tail)
    return values


class Budget:
    def __init__(self, group):
        self.fraction, self.cap = POLICIES[group]
        self.spent = 0

    def candidate(self, t):
        from run import DENOMINATOR, THRESHOLD, product
        from zkfedlora.aggregation_error_bench import quantized_factors
        from zkfedlora.tinystories_federated_bench import adapter_from_json
        if self.fraction:
            u, s, vt = np.linalg.svd(t, full_matrices=False)
            for f in (self.fraction, self.fraction/2):
                scale = np.sqrt(contract(s, np.sqrt(THRESHOLD)/DENOMINATOR, f))
                a = adapter_from_json(quantized_factors(u[:,:8]*scale, scale[:,None]*vt[:8]), rank=8)
                if residual(product(a)-t, DENOMINATOR) <= THRESHOLD:
                    return a
        return truncate(t, 8)

    def allow(self, valid, lifts):
        if not valid:
            return False
        if any(lifts):
            if self.spent >= self.cap:
                return False
            self.spent += 1
        return True


def task(job):
    return horizon.worker(job, Budget(job[1]))


def run(root, out, workers):
    import torch
    model, proj, bases, draws, cal, test = setup(root, out)
    horizon.CONTEXT = model, proj, bases, draws, torch.tensor(cal), torch.tensor(test), out
    jobs = [(s,g) for s in horizon.SEEDS for g in POLICIES]
    with mp.get_context('fork').Pool(workers) as pool:
        batches = pool.map(task, jobs, chunksize=1)
    save(out, 'budget.csv', horizon.HEADER, (row for batch in batches for row in batch))


if __name__ == '__main__':
    run(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
