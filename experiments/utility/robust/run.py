"""P3.2.27. Run scan, freeze plans, then bench. Times are seconds."""
from pathlib import Path
import subprocess as sp
import os,sys,json,random,tempfile
ROOT=Path(__file__).resolve().parents[3]
R=ROOT/'experiments/results/utility/robust'
R.mkdir(exist_ok=True,parents=True)
groups={(128,3):[2,4,5],(256,2):[1,2,4],(64,5):[2,4,8],
        (64,10):[1,2,4],(128,4):[1,2,4],(256,3):[1,2,4]}
def save(f,d):
    tmp=f.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,sort_keys=True)+'\n')
    tmp.replace(f)
def schedule(w,n):
    rs=groups[w,n]
    rng=random.Random(327000+w*100+n)
    caps=rng.sample(rs,3)
    cells=[(c,r) for c in rs for r in rs if r<=c]
    blocks=[]
    for _ in range(3):
        p=rng.sample(cells,6)
        blocks.extend([p,p[::-1]])
    return caps,blocks

def read(p):
    for line in p.stdout:
        if line.startswith('ROW '):return json.loads(line[4:])
        print(line,flush=True)
    raise RuntimeError(f'worker stopped {p.wait()}')

def check(w,n,d,scans):
    caps,blocks=schedule(w,n)
    assert (d['w'],d['n'])==(w,n)
    assert len(d['blocks'])<=6
    for s in d['sessions']:
        assert [x['c'] for x in s['cold']]==caps
        for x,y in zip(s['cold'],s['warm']):
            assert (x['w'],x['n'],x['C'])==(w,n,scans[str(x['c'])]['C'])
            assert x['D']==1<<(x['C']-1).bit_length() and min(x['setup'],x['compile'])>0
            assert y['ok'] and y['r']==y['c']==x['c'] and y['trial']==-1
    for j,b in enumerate(d['blocks']):
        assert 0<=b['session']<len(d['sessions'])
        assert [(x['c'],x['r']) for x in b['rows']]==blocks[j]
        assert all(x['ok'] and x['trial']==j and min(x['prove'],x['verify'])>0 for x in b['rows'])

def run(scan,tmp):
    overlay=tmp/'overlay.json'
    save(overlay,{'Replace':{str(ROOT/'proof/worker327_test.go'):str(Path(__file__).resolve().with_name('worker_test.go'))}})
    for w,n in groups:
        sf=R/f'scan-{w}-{n}.json'
        f=R/f'bench-{w}-{n}.json'
        caps,blocks=schedule(w,n)
        if scan and sf.exists():continue
        scans={} if scan else json.loads(sf.read_text())
        d={'w':w,'n':n,'sessions':[],'blocks':[]}
        if not scan and f.exists():
            d=json.loads(f.read_text())
            check(w,n,d,scans)
            if len(d['blocks'])==6:continue
        workers={}
        cold=[]; warm=[]
        try:
            for c in caps:
                exe=tmp/f'b{w}_{c}'
                if not exe.exists():
                    tags=f'zkfed_packed_statement zkfed_width{w} zkfed_rank{c}'
                    sp.run(['go','test','-vet=off','-overlay',overlay,'-tags',tags,'-c','-o',exe],cwd=ROOT/'proof',check=True)
            def measure(c,r,j):
                p=workers[c]
                print(j,r,file=p.stdin,flush=True)
                return read(p)
            for c in caps:
                print('init',w,n,c,flush=True)
                p=sp.Popen([exe.parent/f'b{w}_{c}','-test.run=^TestResident327$','-test.timeout=2h'],
                      stdin=sp.PIPE,stdout=sp.PIPE,text=True,
                      env=dict(os.environ,CLIENTS327=str(n),SCAN327=str(int(scan))))
                workers[c]=p
                x=read(p)
                assert (x['w'],x['n'],x['c'])==(w,n,c)
                if scan:scans[str(c)]=x
                else:
                    cold.append(x)
                    warm.append(measure(c,c,-1))
            if scan:
                save(sf,scans)
                continue
            d['sessions'].append(dict(cold=cold,warm=warm))
            check(w,n,d,scans)
            save(f,d)
            for j in range(len(d['blocks']),6):
                rows=[measure(c,r,j) for c,r in blocks[j]]
                d['blocks'].append(dict(session=len(d['sessions'])-1,rows=rows))
                check(w,n,d,scans)
                save(f,d)
                print('complete',w,n,j+1,flush=True)
        finally:
            for p in workers.values():p.stdin.close()
            for p in workers.values():
                if p.wait():raise RuntimeError('worker failed')
if __name__=='__main__':
    os.environ['GOMAXPROCS']='4'
    assert sys.argv[1] in ('scan','bench')
    if sys.argv[1]=='bench':assert (R/'lock.json').exists()
    with tempfile.TemporaryDirectory() as tmp:run(sys.argv[1]=='scan',Path(tmp))
