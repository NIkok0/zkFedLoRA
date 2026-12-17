"""Causal group allocation using the first local training window before SGD."""
import itertools
import random
import sys
import time
from pathlib import Path

CASES = ('fixed','balanced','random','gradient','spectral')
OPTIONS = [p for p in itertools.product((2,4,5,8),repeat=4) if sum(p)==19]


def choose(mode, energy):
    # Rows contain squared singular values in descending order.
    if mode=='gradient':
        norms = [sum(row)**0.5 for row in energy]
        def score(p):
            return sum(r*n for r,n in zip(p,norms))
    elif mode=='spectral':
        def score(p):
            return sum(sum(row[:r]) for r,row in zip(p,energy))
    else:
        raise ValueError(mode)
    return max(OPTIONS,key=score)


def select(mode,seed,number,state,batch,keys,*,observe=None):
    import numpy as np
    import torch
    from generate import CLIENTS, STEPS
    from zkfedlora.tinystories_joint_projection import set_joint
    from zkfedlora.tinystories_dynamic_loop import adapter_from_json

    start = time.perf_counter()
    model,projs,_,draws,_,_ = batch
    rng = random.Random(seed*100+number)
    policies = []
    if mode in ('gradient','spectral'):
        set_joint(projs,{k:adapter_from_json(v,rank=8 if k=='v_proj' else 4)
                         for k,v in state.items()})
    for key in keys:
        if mode in ('fixed','balanced'):
            policies.append('2458' if mode=='fixed' else '4555')
            continue
        if mode=='random':
            ranks = rng.choice(OPTIONS)
        else:
            energy = []
            for client in CLIENTS:
                ids = draws[key][client][(number-1)*STEPS]
                model.zero_grad(set_to_none=True)
                logits = model(torch.tensor([ids[:-1]]),use_cache=False).logits[0]
                torch.nn.functional.cross_entropy(logits,torch.tensor(ids[1:])).backward()
                layer = projs['v_proj']
                x = layer.input.reshape(-1,64).double()
                g = layer.output.grad.detach().reshape(-1,64).double()
                grad = (x.T@g).numpy()
                if not np.isfinite(grad).all():
                    raise ValueError('invalid probe')
                if mode=='gradient':
                    energy.append([float((grad*grad).sum())])
                else:
                    energy.append((np.linalg.svd(grad,compute_uv=False)**2).tolist())
            ranks = choose(mode,energy)
            if observe is not None:
                observe(ranks,energy)
        policies.append(''.join(map(str,ranks)))
    print('selection_s',mode,number,time.perf_counter()-start,flush=True)
    return policies


if __name__=='__main__':
    from hetero_replay import replay
    replay(Path(sys.argv[1]),Path(sys.argv[2]),CASES,seed=int(sys.argv[3]),select=select)
