"""Private replay for one complete run and additional transition samples."""
import json
from pathlib import Path
import sys
import horizon
import joint
from constrained import BASE
from frontier import SEEDS, Selector
from frontier_stats import read

PRIMARY = 32808
EXTRA = 32806


class Capture(Selector):
    def finish(self,n,pending,accepted):
        accepted = super().finish(n,pending,accepted)
        if not accepted:
            raise ValueError(n)
        for k,a in pending.items():
            obj = dict(before=joint.encode(self.before[k]),candidate=joint.encode(a),
                       clients=list(map(joint.encode,self.clients[k])))
            (self.out/f'{self.seed}-{n}-{k}.json').write_text(json.dumps(obj))
        return True


def capture(root,out):
    import torch
    from run import SOURCE,joint_inputs
    path = root/'tiny-stories-1m'
    model,proj,bases,*_ = joint_inputs(path,path/'TinyStoriesV2-GPT4-valid.txt',SOURCE,1)
    out.mkdir(mode=0o700)
    draws,cal,test = horizon.windows(path,out,seeds=SEEDS,split=32800,offset=32,
                        exclude=(BASE/'horizon_windows.csv',BASE/'joint_windows.csv'))
    if (out/'horizon_windows.csv').read_bytes()!=(BASE/'frontier_windows.csv').read_bytes():
        raise ValueError('split')
    horizon.CONTEXT = model,proj,bases,draws,torch.tensor(cal),torch.tensor(test),out
    history = read(BASE)
    for s in (PRIMARY,EXTRA):
        audit = Capture(s,'aware',out)
        rows = horizon.worker((s,'aware'),audit=audit,solver=audit.solve_layer)
        for row,old in zip(rows,history[s,'aware'],strict=True):
            if row[2:14]!=tuple(old[k] for k in horizon.HEADER[2:14]):
                raise ValueError(row[:3])
        (out/f'{s}.matched').touch()


if __name__=='__main__':
    capture(Path(sys.argv[1]),Path(sys.argv[2]))
