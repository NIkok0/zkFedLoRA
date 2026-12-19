"""Replay public low8 metrics and cross-check both integer paths on private inputs."""
import json
from pathlib import Path
import sys
import numpy as np
from analyze import save
from constrained import BASE
from dual import DEN,BOUND
from frontier import SEEDS
from frontier_stats import read
import horizon
from joint import normalized
from joint_proof import pad,command
from menu_inputs import Capture,PRIMARY
from menu_chain import write,digest,rank,select

SCALE = 1<<24


def quantize(c):
    # Normalize before rounding. The circuit recomputes the rounded trace.
    g = c*(64/np.trace(c))
    vals,q = np.linalg.eigh(g)
    tail = vals[:-8].mean()
    x = (q[:,-8:]*np.sqrt(np.maximum(0,vals[-8:]-tail))).T
    return int(np.rint(tail*SCALE**2)),np.rint(x*SCALE).astype(np.int64)


def evaluate(case,c):
    tail,x = quantize(c)
    factors = case['clients']+[case['candidate']]
    u = np.hstack([np.array(a['b'],object).reshape(64,-1)*w for a,w in zip(factors,[1,1,1,1,-4],strict=True)])
    v = np.vstack([np.array(a['a'],object).reshape(-1,64) for a in factors])
    e = u@v
    p = np.sum(e*e)
    y = x@e
    energy = tail*p+np.sum(y*y)
    z = x@u
    right = v@v.T
    gram = np.sum((u.T@u)*right)
    if gram!=p or energy!=tail*gram+np.sum((z.T@z)*right):
        raise ValueError('Gram mismatch')
    trace = 64*tail+np.sum(x.astype(object)**2)
    actual = normalized(e.astype(float)/DEN,c)
    fixed = np.sqrt(64*energy/(trace*DEN**2))
    margin = trace*DEN**2-64*500**2*energy
    # Conservative spectral bound for all errors satisfying the parameter limit.
    g = c*(64/np.trace(c))
    rounded = (np.eye(64)*tail+x.T@x)*(64/trace)
    bound = np.linalg.norm(g-rounded,2)*BOUND/DEN**2
    if abs(fixed**2-actual**2)>bound+1.e-18:
        raise ValueError('quantization bound')
    return dict(tail=tail,x=x.flatten().tolist()),(p,energy,trace,margin,actual,fixed,bound)


class Metrics(Capture):
    def solve_layer(self,k,t,c):
        self.metrics.append(c.copy())
        return super().solve_layer(k,t,c)


def export(root,menu,out,all_rounds=False):
    import torch
    from run import SOURCE,joint_inputs
    path = root/'tiny-stories-1m'
    model,proj,bases,*_ = joint_inputs(path,path/'TinyStoriesV2-GPT4-valid.txt',SOURCE,1)
    out.mkdir(mode=0o700)
    draws,cal,test = horizon.windows(path,out,seeds=SEEDS,split=32800,offset=32,
                                    exclude=(BASE/'horizon_windows.csv',BASE/'joint_windows.csv'))
    if (out/'horizon_windows.csv').read_bytes()!=(BASE/'frontier_windows.csv').read_bytes():
        raise ValueError('windows')
    horizon.CONTEXT = model,proj,bases,draws,torch.tensor(cal),torch.tensor(test),out
    audit = Metrics(PRIMARY,'aware',out)
    audit.metrics = []
    rows = horizon.worker((PRIMARY,'aware'),audit=audit,solver=audit.solve_layer)
    results = []
    base = write(out/'base.json',[0]*4096)
    for row,old in zip(rows,read(BASE)[PRIMARY,'aware'],strict=True):
        n = row[2]
        if row[2:14]!=tuple(old[f] for f in horizon.HEADER[2:14]):
            raise ValueError(n)
        for j,k in enumerate(horizon.LAYERS):
            case = json.loads((out/f'{PRIMARY}-{n}-{k}.json').read_text())
            cap = select('adaptive',rank(case['before']),rank(case['candidate']))
            metric,values = evaluate(case,audit.metrics[2*(n-1)+j])
            p,energy,trace,margin,actual,fixed,bound = values
            key = k.split('_')[0]
            if p!=old[key+'_sq'] or abs(actual-old[key+'_act'])>1e-12:
                raise ValueError('replay mismatch')
            results.append((n,key,cap,*values,digest(metric)))
            if not all_rounds and n not in (2,12,14,19):
                continue
            d = out/f'{n}-{key}'
            d.mkdir(mode=0o700)
            tool = menu/f'r{cap}'
            clients = [pad(a,cap) for a in case['clients']]
            output = pad(case['candidate'],cap)
            write(d/'metric.json',metric)
            write(d/'witness.json',dict(clients=clients,candidate=output))
            accepted = []
            for i,a in zip((7,9,11,13),clients,strict=True):
                _,log = command(tool,'projection-round-bindings',base,write(d/f'{i}.json',a))
                accepted.append(dict(client_id=i,adapter_digest=json.loads(log.splitlines()[-1])['initial_adapter']))
            receipt = write(d/'receipt.json',dict(accepted=accepted,state_digest=digest([PRIMARY,n,k,case])))
            command(tool,'plan-aggregation-error',receipt,write(d/'candidate.json',output),1,1,1,1,BOUND,d/'plan.json')
    save(out,'activation_fixed.csv','round layer capacity parameter_sq energy trace margin fp64 fixed squared_bound metric_hash'.split(),results)


if __name__=='__main__':
    export(*map(Path,sys.argv[1:4]),all_rounds=sys.argv[4:]==["--all-rounds"])
