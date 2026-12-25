import json,os,sys,subprocess as sp,itertools,tempfile
from pathlib import Path
D=Path(__file__).resolve().parent
ROOT=D.parents[2]
R=ROOT/'experiments/results/utility/boundary'
R.mkdir(exist_ok=True,parents=True)
GRID=list(itertools.product([64,128,256],[2,4,8],[2,4,8,16]))
MODES=['dense','shared']
def path(s,m,kind='scan'):
    return R/('%s-%d-%d-%d-%s.json'%(kind,*s,m))
def load(s,m,kind='scan'):
    a=json.loads(path(s,m,kind).read_text())
    assert tuple(a[k] for k in ['width','rank','clients','mode'])==(*s,m)
    assert a['domain']==1<<(a['constraints']-1).bit_length()
    if kind=='scan':assert a['solve_s']>0
    else:
        assert [x['trial'] for x in a['trials'] if min(x['prove_ms'],x['verify_ms'],x['proof_bytes'])>0]==list(range(5))
    return a
def build(dst):
    dst.mkdir(exist_ok=True,parents=True)
    overlay=dst/'overlay.json'
    overlay.write_text(json.dumps({'Replace':{str(ROOT/'proof/grid335_test.go'):str(D/'grid_test.go')}}))
    for w,r in itertools.product([64,128,256],[8,4,2]):
        exe=dst/f'w{w}r{r}'
        sp.run(['go','test','-vet=off','-overlay',overlay,'-tags',f'zkfed_width{w} zkfed_rank{r} zkfed_packed_statement','-c','-o',exe],cwd=ROOT/'proof',check=True)
def run(dst,kind,shapes):
    for s in shapes:
        w,r,n=s
        for m in MODES:
            f=path(s,m,kind)
            if not f.exists():
                print('start',f.name,flush=True)
                sp.run([dst/f'w{w}r{r}','-test.run=^TestGrid335$','-test.timeout=3h'],check=True,
                    env=dict(os.environ,SCALE_CLIENTS=str(n),MODE335=m,GRID335=str(f),PROVE335=str(int(kind=='prove'))))
            load(s,m,kind)
def paired(dst,s):
    w,r,n=s
    target=R/('paired-%d-%d-%d.csv'%s)
    if target.exists():return
    with tempfile.TemporaryDirectory(dir=R) as tmp:
        sp.run([dst/f'w{w}r{r}','-test.run=^TestJointScale$','-test.timeout=3h','-test.v'],check=True,
               env=dict(os.environ,SCALE_CLIENTS=str(n),SCALE_FOLDER=tmp))
        (Path(tmp)/('scale_%d_%d_%d.csv'%s)).replace(target)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    os.environ.update(GOMAXPROCS='4',GOMEMLIMIT='6000MiB')
    dst=Path(sys.argv[1]).resolve()
    action=sys.argv[2]
    shapes=[tuple(map(int,s.split(','))) for s in sys.argv[3:]] or GRID
    if action=='build':build(dst)
    elif action=='paired':
        for s in shapes:paired(dst,s)
    elif action in ('scan','prove'):run(dst,action,shapes)
    else:raise ValueError(action)
