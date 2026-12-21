"""Reject a valid second proof under a different approved calibration."""
from contextlib import ExitStack
from pathlib import Path
import secrets
import sys

from activation_stats import BASE
from analyze import save
from closed_loop import state_id
from frontier import SEEDS
from frontier_stats import read
import horizon
from online import Gate,Worker,profiles


class Mismatch:
    def __init__(self,worker):
        self.worker,self.info = worker,worker.info
        self.seen = []

    def request(self,**req):
        if req['mode']=='register':
            return self.worker.request(**req)
        if self.seen:
            if req['expected']==self.first:
                raise ValueError('negative control needs two different versions')
            req['expected'] = self.first
        else:
            self.first = req['expected']
        reply = self.worker.request(**req)
        self.seen.append(reply['ok'])
        return reply


def run(root,tools,out):
    import torch
    from run import SOURCE,joint_inputs
    path = root/'tiny-stories-1m'
    out.mkdir(mode=0o700)
    draws,cal,test = horizon.windows(path,out,seeds=SEEDS,split=32800,offset=32,
                            exclude=(BASE/'horizon_windows.csv',BASE/'joint_windows.csv'))
    rows = []
    seed = 32803
    genesis = read(BASE)[seed,'aware'][0]['start']
    with ExitStack() as stack:
        costs = profiles()
        worker = Worker(tools/'worker5',5,costs,stack)
        for policy in ('legacy','selector'):
            model,proj,bases,*_ = joint_inputs(path,path/'TinyStoriesV2-GPT4-valid.txt',SOURCE,1)
            horizon.CONTEXT = model,proj,bases,draws,torch.tensor(cal),torch.tensor(test),out
            bad = Mismatch(worker)
            gate = Gate(seed,'aware',out)
            gate.policy,gate.costs,gate.workers = policy,costs,{5:bad}
            gate.salts = {('out_proj',1):'00'+secrets.token_hex(31),('v_proj',0):'00'+secrets.token_hex(31)}
            gate.metrics,gate.approved = {},{}
            gate.last,gate.done,gate.head = genesis,0,'genesis'
            try:
                horizon.worker((seed,'aware'),audit=gate,solver=gate.solve_layer)
            except ValueError as exc:
                if str(exc)!='verification gate refused the update':
                    raise
            else:
                raise ValueError('unexpected acceptance')
            if (bad.seen!=[True,False] or gate.done or gate.head!='genesis' or
                gate.last!=genesis or state_id(gate.before)!=genesis):
                raise ValueError('partial release')
            rows.append((seed,policy,*bad.seen,gate.done,gate.last,gate.head))
    save(out,'online_negative.csv','seed policy out_ok v_ok completed state head'.split(),rows)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
