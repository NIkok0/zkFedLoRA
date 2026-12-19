"""Six independent policies and optional replay of archived proof inputs."""
import csv
import gzip
import json
import multiprocessing as mp
from pathlib import Path
import sys
import numpy as np
from analyze import save
from closed_loop import truncate
from constrained import BASE,residual
from dual import solve,DEN,RANKS
import horizon
import joint

SEEDS = tuple(range(32801,32813))
MODES = ('joint','binary','fine','uniform','aware','split')


def limit(group,k):
    if group=='split':
        return .0016 if k=='out_proj' else np.sqrt(2*joint.LIMIT**2-.0016**2)
    return joint.LIMIT


class Selector(joint.Audit):
    def solve_layer(self,k,t,c):
        from run import product
        from zkfedlora.aggregation_error_bench import quantized_factors
        from zkfedlora.tinystories_federated_bench import adapter_from_json
        shrink = {'uniform':'uniform','aware':'aware','split':'aware'}.get(self.mode,'none')
        ranks = (4,8) if self.mode=='binary' else RANKS
        choice,bounds = solve(t,c,limit(self.mode,k),ranks,shrink)
        if choice is None:
            candidate = truncate(t,8)
            e = product(candidate)-t
            sq,act = residual(e,DEN),joint.normalized(e,c)
            rank = 8
        else:
            rank,b,a,sq,act = choice
            candidate = adapter_from_json(quantized_factors(b,a),rank=rank)
            np.testing.assert_array_equal(product(candidate),b@a)
        self.actual[k] = act
        self.guards[k] = int(bounds[4][2]>1+1e-8)
        return candidate,sq,int(rank>4)

    def finish(self,n,pending,accepted):
        accepted = accepted and all(v<=limit(self.mode,k) for k,v in self.actual.items())
        accepted = super().finish(n,pending,accepted)
        if self.mode=='aware' and accepted and n<=4:
            for k,a in pending.items():
                r,o = self.before[k].a.shape[0],a.a.shape[0]
                if r==o==5:
                    obj = dict(clients=list(map(joint.encode,self.clients[k])),candidate=joint.encode(a))
                    (self.out/f'aware-{self.seed}-{n}-{k}-5-5.json').write_text(json.dumps(obj))
        return accepted


def task(job):
    seed,mode = job
    audit = Selector(seed,mode,horizon.CONTEXT[-1])
    if mode=='joint':
        return horizon.worker(job,joint.budget(.95),audit)
    return horizon.worker(job,audit=audit,solver=audit.solve_layer)


def run(root,out,workers,replay=False):
    import torch
    from run import SOURCE,joint_inputs
    path = root/'tiny-stories-1m'
    model,proj,bases,*_ = joint_inputs(path,path/'TinyStoriesV2-GPT4-valid.txt',SOURCE,1)
    out.mkdir(mode=0o700)
    draws,cal,test = horizon.windows(path,out,seeds=SEEDS,split=32800,offset=32,
                        exclude=(BASE/'horizon_windows.csv',BASE/'joint_windows.csv'))
    (out/'horizon_windows.csv').rename(out/'frontier_windows.csv')
    horizon.CONTEXT = model,proj,bases,draws,torch.tensor(cal),torch.tensor(test),out
    jobs = [(s,g) for s in SEEDS for g in MODES]
    if replay:
        jobs = [(s,'aware') for s in SEEDS[:3]]
    with mp.get_context('fork').Pool(workers) as pool:
        batches = pool.map(task,jobs,chunksize=1)
    if replay:
        with gzip.open(BASE/'frontier.csv.gz','rt') as f:
            prior = [r for r in csv.reader(f) if r[1]=='aware' and int(r[0]) in SEEDS[:3]]
        for row,old in zip((r for b in batches for r in b),prior,strict=True):
            if list(map(str,row[:14]))!=old[:14]:
                raise ValueError(row[:3])
        (out/'matched').touch()
    else:
        save(out,'frontier.csv',horizon.HEADER+joint.Audit.fields,(r for b in batches for r in b))


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),sys.argv[4:]==['--replay'])
