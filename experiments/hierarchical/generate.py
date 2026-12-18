"""One round per cohort. The existing 768 training windows are each used once."""
import hashlib
import json
import random
import sys
from pathlib import Path

from zkfedlora.tinystories_dynamic_loop import ROOT, encoded, joint_inputs, joint_initial, joint_terminals, LAYERS
from zkfedlora.tinystories_aggregation_loop import CLIENTS, STEPS


def inputs(root, rank=4):
    folder = root/'tiny-stories-1m'
    return joint_inputs(folder,folder/'TinyStoriesV2-GPT4-valid.txt',
                        ROOT/'results/tinystories_alignment_long_horizon',2,
                        ranks=dict(v_proj=rank,out_proj=4))


def generate(root,work):
    model,projs,bases,draws,heldout,meta = inputs(root)
    pairs = [(seed,c,i) for seed in sorted(draws) for c in CLIENTS
             for i in range(0,len(draws[seed][c]),STEPS)]
    if len(pairs)!=384 or STEPS!=2 or len(heldout)!=128:
        raise ValueError('unexpected training split')
    random.Random(275).shuffle(pairs)
    work.mkdir(parents=True,exist_ok=True)
    for index in range(6):
        seed = 27500+index
        start = joint_initial(seed,projs)
        group = pairs[64*index:64*(index+1)]
        updates = {name:[] for name in LAYERS}
        for offset in range(0,64,4):
            draw = {client:draws[s][c][i:i+2] for client,(s,c,i)
                    in zip(CLIENTS,group[offset:offset+4],strict=True)}
            result = joint_terminals(model,projs,bases,start,draw,1)
            for name in LAYERS:
                updates[name].extend(encoded(a) for a in result[name])
        raw = json.dumps(updates,sort_keys=True).encode()
        (work/f'{seed}.json').write_bytes(raw)
        print(seed,hashlib.sha256(raw).hexdigest(),flush=True)


if __name__=='__main__':
    generate(*map(Path,sys.argv[1:]))
