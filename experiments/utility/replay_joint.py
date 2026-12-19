"""Reconstruct local targets only after matching P3.2.7 state and residual records."""
import multiprocessing as mp
from pathlib import Path
import sys
import numpy as np
import horizon
import joint
from constrained import BASE
from joint_stats import load


class Capture(joint.Audit):
    def check(self,k,t,c,candidate,sq,lift):
        self.targets.append((t,c))
        return super().check(k,t,c,candidate,sq,lift)


def worker(s):
    out = horizon.CONTEXT[-1]
    audit = Capture(s,'joint',out)
    audit.targets = []
    rows = horizon.worker((s,'joint'),joint.budget(.95),audit)
    for row, prior in zip(rows,HISTORY[s,'joint'],strict=True):
        if row[4:8] != tuple(prior[k] for k in ('start','end','out_sq','v_sq')):
            raise ValueError((s,row[2]))
    np.save(out/f'{s}.npy',np.stack(audit.targets))


def run(root,out,workers):
    global HISTORY
    import torch
    from run import SOURCE,joint_inputs
    path = root/'tiny-stories-1m'
    model,proj,bases,*_ = joint_inputs(path,path/'TinyStoriesV2-GPT4-valid.txt',SOURCE,1)
    out.mkdir(mode=0o700)
    draws,cal,test = horizon.windows(path,out,seeds=joint.SEEDS,split=32700,offset=16,
                                     exclude=(BASE/'horizon_windows.csv',))
    if (out/'horizon_windows.csv').read_bytes() != (BASE/'joint_windows.csv').read_bytes():
        raise ValueError('window mismatch')
    HISTORY = load(BASE)
    horizon.CONTEXT = model,proj,bases,draws,torch.tensor(cal),torch.tensor(test),out
    with mp.get_context('fork').Pool(workers) as pool:
        pool.map(worker,joint.SEEDS,chunksize=1)


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
