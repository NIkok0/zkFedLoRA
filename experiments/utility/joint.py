"""P3.2.7: independent joint-budget runs with measured CPU and Q16 payloads."""
from pathlib import Path
import json
import multiprocessing as mp
import sys
import time

import numpy as np

from analyze import save
from budget import Budget
from constrained import BASE, residual
import horizon

SEEDS = tuple(range(32701,32713))
MODES = {'fixed':None, 'free':0., 'q25':.25, 'q50':.5, 'q75':.75, 'q95':.95, 'joint':.95, 'joint4':.95, 'joint8':.95}
LIMIT = .002
GUARDS = {'joint':LIMIT, 'joint4':.004, 'joint8':.008}


def normalized(e,c):
    return np.sqrt(max(0.,np.sum(e*(c@e))*len(c)/np.trace(c)))


def wire(a):
    return np.asarray(a.a.rows,dtype='<i4').tobytes()+np.asarray(a.b.rows,dtype='<i4').tobytes()


def encode(a):
    return {k:[x for row in getattr(a,k).rows for x in row] for k in ('a','b')}


def budget(f):
    b = Budget('strong')
    b.fraction = f
    return b


class Audit:
    fields = ['out_act','v_act','out_guard','v_guard','train_cpu','agg_cpu',
              'upload_bytes','download_bytes']
    def __init__(self,seed,mode,out):
        self.seed,self.mode,self.out = seed,mode,out
        self.logs = []
        self.limit = GUARDS.get(mode,LIMIT)
        self.saved = set()

    def begin(self,state):
        self.actual = {}
        self.guards = {}
        self.before = state
        self.start = time.process_time()

    def trained(self,clients):
        self.mid = time.process_time()
        self.clients = clients

    def check(self,k,t,c,candidate,sq,lift):
        from run import product, DENOMINATOR, THRESHOLD
        value = normalized(product(candidate)-t,c)
        guard = value > self.limit
        if self.mode in GUARDS and (guard or sq > THRESHOLD):
            for f in (.75,.5,.25,0.) if lift else (.95,.75,.5,.25,0.):
                a = budget(f).candidate(t)
                e = product(a)-t
                cost, act = residual(e,DENOMINATOR), normalized(e,c)
                if cost <= THRESHOLD and act <= self.limit:
                    candidate,sq,lift,value = a,cost,True,act
                    break
        self.actual[k],self.guards[k] = value,int(guard)
        return candidate,sq,lift

    def finish(self,n,pending,accepted):
        end = time.process_time()
        valid = accepted and max(self.actual.values()) <= self.limit
        if self.mode in GUARDS:
            accepted = valid
        upload = sum(len(wire(a)) for xs in self.clients.values() for a in xs)
        download = 4*sum(len(wire(a)) for a in pending.values()) if accepted else 0
        self.logs.append((*self.actual.values(),*self.guards.values(),self.mid-self.start,
                          end-self.mid,upload,download))
        if self.mode in ('q95','joint') and accepted:
            for k,a in pending.items():
                pair = self.before[k].a.shape[0],a.a.shape[0]
                if pair not in self.saved:
                    self.saved.add(pair)
                    file = self.out/f'{self.mode}-{self.seed}-{n}-{k}-{pair[0]}-{pair[1]}.json'
                    file.write_text(json.dumps(dict(clients=list(map(encode,self.clients[k])),
                                                    candidate=encode(a))))
        return accepted


def task(job):
    seed, mode = job
    policy = None if mode == 'fixed' else budget(MODES[mode])
    return horizon.worker(job,policy,Audit(seed,mode,horizon.CONTEXT[-1]))


def run(root,out,workers):
    import torch
    from run import SOURCE,joint_inputs
    path = root/'tiny-stories-1m'
    model, proj, bases, _, _, _ = joint_inputs(path,path/'TinyStoriesV2-GPT4-valid.txt',SOURCE,1)
    out.mkdir(mode=0o700)
    draws, cal, test = horizon.windows(path,out,seeds=SEEDS,split=32700,offset=16,exclude=(BASE/'horizon_windows.csv',))
    (out/'horizon_windows.csv').rename(out/'joint_windows.csv')
    horizon.CONTEXT = model,proj,bases,draws,torch.tensor(cal),torch.tensor(test),out
    jobs = [(s,g) for s in SEEDS for g in MODES]
    with mp.get_context('fork').Pool(workers) as pool:
        batches = pool.map(task,jobs,chunksize=1)
    save(out,'joint.csv',horizon.HEADER+Audit.fields,(r for batch in batches for r in batch))


if __name__ == '__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
