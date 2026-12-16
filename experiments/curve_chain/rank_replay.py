"""Matched TinyStories client draws with native rank-specific updates after round 1."""
import json
import math
import sys
from pathlib import Path

from chain import STEP, TAU, digest, require, write
from generate import inputs, joint_initial, joint_terminals, encoded, LAYERS
from numeric import product, squared, compress
from zkfedlora.tinystories_dynamic_loop import adapter_from_json, joint_nll


def replay(root, work, rank):
    seed = 27602
    folder = work/str(rank)
    folder.mkdir()
    state = None
    radii = []
    for number in range(1,5):
        if number in (1,2):
            model, proj, bases, draws, heldout, _ = inputs(root, 4 if number==1 else rank)
        if number==1:
            state = joint_initial(seed, proj)
        start = {k:encoded(a) for k,a in state.items()}
        clients = {k:[] for k in LAYERS}
        sources = sorted(draws)[4:8]
        for s in sources:
            terms = joint_terminals(model,proj,bases,state,draws[s],number)
            for name in LAYERS:
                clients[name].extend(map(encoded,terms[name]))
        sizes = {'out_proj':4, 'v_proj':rank}
        for name in LAYERS:
            xs = clients[name]
            require(len(xs)==16,'client count')
            partial = [sum(map(product,xs[i:i+4])) for i in range(0,16,4)]
            mid = [compress(x,4,sizes[name]) for x in partial]
            approx = 4*sum(map(product,mid))
            final = compress(approx,16,sizes[name])
            state[name] = adapter_from_json(final,rank=sizes[name])
            if name!='v_proj' or number==1:
                continue
            require(all(len(x['a'])==rank*64 for x in xs+[start[name]]+mid+[final]),'rank')
            errors = [squared(x-4*product(y)) for x,y in zip(partial,mid)]
            errors.append(squared(approx-16*product(final)))
            units = [(math.isqrt(e-1)//STEP+1) if e else 0 for e in errors]
            exact = squared(sum(partial)-16*product(final))
            total = sum(units)*STEP
            require(exact<=total**2<=TAU,'radius')
            radii.append(total)
            for i,candidate in enumerate(mid+[final]):
                node = f'{number}-v_proj-{i}'
                write(folder/f'{node}.private',dict(clients=mid if i==4 else xs[i*4:i*4+4],candidate=candidate))
                write(folder/f'start-{number}-{i}.private',start[name])
                write(folder/f'{node}.meta',dict(radius=units[i]*STEP,
                      context=digest(['rank2104',seed,rank,node,sources,start,clients,mid,final,units])))
        print('training',rank,number,digest([draws[s] for s in sources]),digest(clients),
              radii[-1] if radii else 0,flush=True)
    print('result',rank,sum(radii),joint_nll(model,proj,state,heldout),flush=True)
    require(sum(radii)<=3*math.isqrt(TAU)//2,'aggregate cap')


if __name__=='__main__':
    for r in [4,5,8]:
        replay(Path(sys.argv[1]),Path(sys.argv[2]),r)
