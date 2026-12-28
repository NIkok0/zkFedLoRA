"""Reuse P327's atomic block writer, proof fixture and verifier unchanged."""
from pathlib import Path
import os,sys,json,random,tempfile
from importlib.util import module_from_spec, spec_from_file_location

# Load only the shared worker. Its sibling plan.py must not shadow tail/plan.py.
spec = spec_from_file_location('worker327', Path(__file__).resolve().parents[1]/'robust/run.py')
worker = module_from_spec(spec)
spec.loader.exec_module(worker)

R=worker.R.parent/'tail'
R.mkdir(exist_ok=True)
GROUPS=[(64,10),(64,6),(128,5)]
RS=[1,2,4]
def configure(i):
    worker.R=R if i<0 else R/f's{i}'
    worker.groups={g:RS for g in GROUPS[i:]+GROUPS[:i]}
    def schedule(w,n):
        rng=random.Random(32800000+w*1000+n*10+max(i,0))
        caps=rng.sample(RS,3)
        cells=[(c,r) for c in RS for r in RS if r<=c]
        blocks=[]
        for _ in range(3):
            p=rng.sample(cells,6)
            blocks.extend([p,p[::-1]])
        return caps,blocks
    worker.schedule=schedule

def stage_scans():
    worker.R.mkdir(exist_ok=True)
    for w,n in GROUPS:
        f=R/f'scan-{w}-{n}.json'
        dest=worker.R/f.name
        if not dest.exists():worker.save(dest,json.loads(f.read_text()))
        assert dest.read_bytes()==f.read_bytes()

def execute(stage,tmp):
    os.environ['GOMAXPROCS']='4'
    if stage=='scan':
        configure(-1)
        worker.run(True,tmp)
    else:
        assert stage=='bench' and (R/'lock.json').exists()
        for i in range(3):
            configure(i)
            stage_scans()
            print('SESSION',i,flush=True)
            worker.run(False,tmp)
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:execute(sys.argv[1],Path(tmp))
