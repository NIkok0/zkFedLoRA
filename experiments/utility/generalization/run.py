import json, os, subprocess, sys, tempfile
from pathlib import Path
D=Path(__file__).resolve().parent
ROOT=D.parents[2]
R=ROOT/'experiments/results/utility/generalization'
R.mkdir(exist_ok=True,parents=True)
groups={(64,2):[2,4,5],(64,4):[2,4,5],(128,3):[2,4,5],(64,8):[2,4,8],
        (64,16):[1,2,4],(64,3):[4,8,16],(256,2):[1,2,4],(512,2):[1,2,4]}
def file(w,n,c,stage):
    return R/f'{stage}-{w}-{n}-{c}.json'
def load(w,n,c,stage):
    d=json.loads(file(w,n,c,stage).read_text())
    assert (d['width'],d['clients'],d['capacity'])==(w,n,c) and d['constraints']>0
    d0=1<<(d['constraints']-1).bit_length()
    if stage=='bench':
        assert d['domain']==d0 and d['constraints']==load(w,n,c,'scan')['constraints']
        assert d['setup']>0 and d['compile']>0
        assert [(x['rank'],x['trial']) for x in d['trials'] if x['ok'] and x['prove']>0 and x['verify']>0]==[(c,-1)]+[(r,j) for j in range(2) for r in groups[w,n] if r<=c]
    d['domain']=d0
    return d
def run(stage,tmp):
    overlay=tmp/'overlay.json'
    overlay.write_text(json.dumps({'Replace':{str(ROOT/'proof/capacity326_test.go'):str(D/'bench_test.go')}}))
    for i,((w,n),ranks) in enumerate(groups.items()):
        if stage=='train' and i>=2 or stage=='test' and i<2: continue
        for c in ranks:
            kind='scan' if stage=='scan' else 'bench'
            f=file(w,n,c,kind)
            if not f.exists():
                exe=tmp/f'b{w}_{c}'
                tags=f'zkfed_packed_statement zkfed_width{w} zkfed_rank{c}'
                print(f.name,flush=True)
                if not exe.exists():
                    subprocess.run(['go','test','-vet=off','-overlay',overlay,'-tags',tags,'-c','-o',exe],cwd=ROOT/'proof',check=True)
                subprocess.run([exe,'-test.run=^TestCapacity326$','-test.timeout=1h'],check=True,
                    env=dict(os.environ,N326=str(n),OUT326=str(f),R326=json.dumps(ranks),RUN326=str(int(kind=='bench'))))
            load(w,n,c,kind)
if __name__=='__main__':
    assert sys.argv[1] in ('scan','train','test')
    os.environ['GOMAXPROCS']='4'
    with tempfile.TemporaryDirectory() as tmp: run(sys.argv[1],Path(tmp))
