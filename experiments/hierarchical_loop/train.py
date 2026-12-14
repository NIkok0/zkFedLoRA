"""Collect candidate trajectories. Policy replay stops on the first rejection."""
import json
import math
import sys
from pathlib import Path

from generate import inputs, LAYERS, CLIENTS, joint_initial, joint_terminals, encoded
from numeric import product, compress, evaluate, squared, S, TOLERANCE_DENOMINATOR
from zkfedlora.tinystories_dynamic_loop import adapter_from_json, joint_nll, digest
from zkfedlora.tinystories_aggregation_loop import factor_average

TAU=(16*S*S)**2//TOLERANCE_DENOMINATOR**2
MODES=('flat','mid4','mid5','mid8','factor')


def aggregate(terms, mode, name):
    xs=[product(encoded(a)) for a in terms]
    out=5 if name=='v_proj' and mode!='factor' else 4
    if mode.startswith('mid'):
        obj,stats=evaluate(xs,4,int(mode[3:]),out)
        errors=list(map(int,stats['local_sse'].split('|')))+[stats['top_sse']]
    else:
        obj=factor_average(terms) if mode=='factor' else compress(sum(xs),16,out)
        errors=[]
    exact=squared(sum(xs)-16*product(obj))
    return adapter_from_json(obj,rank=out),dict(sse=exact,errors=errors)


def train(root,work,index,manifest=None):
    seed=27601+index
    def load(r):
        if not manifest:
            return inputs(root,r)
        from zkfedlora.tinystories_joint_projection import joint_inputs
        folder=root/'tiny-stories-1m'
        return joint_inputs(folder,folder/'TinyStoriesV2-GPT4-valid.txt',Path(manifest),2,
                            ranks=dict(v_proj=r,out_proj=4))
    cache={r:load(r) for r in (4,5)}
    draws=cache[4][3]
    sources=sorted(draws)[4*index:4*index+4]
    if len(sources)!=4 or len(draws)!=12 or len(cache[4][4])!=128:
        raise ValueError('split mismatch')
    schedules=[draws[s] for s in sources]
    windows=[tuple(ids) for draw in schedules for c in CLIENTS for ids in draw[c]]
    if len(windows)!=256 or len(set(windows))!=256:
        raise ValueError('expected 16 clients with 16 distinct windows each')
    def loss(adapters):
        model,projs,_,_,heldout,_=cache[adapters['v_proj'].a.shape[0]]
        return joint_nll(model,projs,adapters,heldout)
    start=joint_initial(seed,cache[4][1])
    initial=loss(start)
    work.mkdir(parents=True,exist_ok=True)
    for mode in MODES:
        state=start
        for i in range(1,9):
            before=digest(state)
            model,proj,bases=cache[state['v_proj'].a.shape[0]][:3]
            terms={k:[] for k in LAYERS}
            for draw in schedules:
                group=joint_terminals(model,proj,bases,state,draw,i)
                for k in LAYERS:
                    terms[k].extend(group[k])
            info={}
            state={}
            for k in LAYERS:
                state[k],info[k]=aggregate(terms[k],mode,k)
            nll=loss(state)
            if not math.isfinite(nll):
                raise ValueError('invalid NLL')
            row=dict(seed=seed,sources=sources,mode=mode,round=i,before=before,after=digest(state),
                     initial=initial,nll=nll,threshold=TAU,metrics=info,
                     clients={k:[encoded(a) for a in terms[k]] for k in LAYERS},
                     final={k:encoded(state[k]) for k in LAYERS})
            (work/f'{seed}-{mode}-{i}.json').write_text(json.dumps(row))
            print(seed,mode,i,round(nll,6),*[info[k]['sse']<=TAU for k in LAYERS],flush=True)


if __name__=='__main__':
    train(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),*sys.argv[4:])
