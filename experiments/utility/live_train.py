"""TinyStories-1M real local SGD, two projections, synchronous aggregation gate."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from activation_inputs import quantize
from closed_loop import LAYERS,state_id,truncate
from constrained import BASE
from horizon import windows
from joint import encode
from menu_chain import digest

CONFIG = json.loads(Path(__file__).with_name('live.json').read_text())
SEED = CONFIG['seed']
SCHEDULE = CONFIG['clients']
IDS = tuple(range(7,7+2*max(SCHEDULE),2))
RANK = CONFIG['rank']
HEADER = 'policy round clients start end inputs nll_initial nll nll_exact kl train_ms gate_ms eval_ms'.split()


def prepare(root,out,*,split=34000,exclude=()):
    import torch
    from run import SOURCE,joint_inputs
    path = root/'tiny-stories-1m'
    model,proj,bases,*_ = joint_inputs(path,path/'TinyStoriesV2-GPT4-valid.txt',SOURCE,1,
                                      ranks={k:RANK for k in LAYERS})
    draws,cal,test = windows(path,out,seeds=[SEED],split=split,offset=32,clients=IDS,
                             exclude=tuple(BASE/f'{k}_windows.csv' for k in ('horizon','joint','frontier'))+exclude)
    return model,proj,bases,draws[SEED],torch.tensor(cal),torch.tensor(test)


def candidate(target,tail,x):
    from dual import projections
    from run import product
    metric = np.eye(64)*(tail/2**48)+(x/2**24).T@(x/2**24)
    metric *= 64/np.trace(metric)
    # Compare the rounded adapters using both limits, independently of the proving path.
    def score(a):
        e = product(a)-target
        return max(np.sum(e*e),np.sum(e*(metric@e)))
    options = (truncate(target@v@v.T,RANK) for _,_,v in projections(target,metric,RANK))
    best = min(options,key=score)
    if score(best)>CONFIG['limit']**2:
        raise ValueError('no feasible rounded candidate')
    return best


def train(context,policy,gate,*,seed=SEED):
    from run import joint_initial,joint_terminals,hidden,reference,effects,product
    model,proj,bases,draws,cal,test = context
    state = joint_initial(seed,proj)
    def weights(adapters):
        return {k:product(a) for k,a in adapters.items()}
    initial = reference(model,hidden(model,proj,weights(state),test),test)[2]
    for n,count in enumerate(SCHEDULE,1):
        t = perf_counter()
        start = state_id(state)
        clients = joint_terminals(model,proj,bases,state,draws,n,participants=IDS[:count])
        exact = {k:np.mean(list(map(product,xs)),axis=0) for k,xs in clients.items()}
        pending = {}
        hidden(model,proj,exact,cal)
        cases = {}
        for k in LAYERS:
            a = proj[k].input.flatten(0,1).numpy()
            tail,x = quantize(a.T@a/len(a))
            pending[k] = candidate(exact[k],tail,x)
            w = dict(clients=list(map(encode,clients[k])),candidate=encode(pending[k]))
            cases[k] = dict(tail=tail,x=x.flatten().tolist(),witness=w)
        end = state_id(pending)
        binding = digest([seed,n,IDS[:count],start,end,cases])
        u = perf_counter()
        # Both layer proofs must verify before this update is installed.
        gate(n,count,start,end,binding,cases)
        state = pending
        v = perf_counter()
        h = hidden(model,proj,exact,test)
        ref = reference(model,h,test)
        alt = hidden(model,proj,weights(state),test)
        kl,delta = effects(model,alt-h,ref)
        exact_nll = ref[2]
        del ref
        yield (policy,n,count,start,end,binding,initial,exact_nll+delta,exact_nll,kl,
               1000*(u-t),1000*(v-u),1000*(perf_counter()-v))
