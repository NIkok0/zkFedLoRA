"""P3.3.3. No training import needed for independent public proof verification."""
from pathlib import Path
import base64,hashlib,json,os,secrets,subprocess,sys
from contextlib import ExitStack
from functools import lru_cache
HERE=Path(__file__).resolve().parent
U=HERE.parents[1]/'results/utility'
R=U/'verified'
R.mkdir(exist_ok=True)
SEEDS=range(33201,33213)
LAYERS=('out_proj','v_proj')
COUNTS=(4,11,4,11)
def sha(d):
    return hashlib.sha256(json.dumps(d,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def fingerprint(b):
    return hashlib.sha256(base64.b64decode(b,validate=True)).hexdigest()
def save(f,data):
    tmp=f.with_suffix('.tmp')
    with tmp.open('w') as h:
        json.dump(dict(data=data,checksum=sha(data)),h,sort_keys=True,allow_nan=False)
        h.write('\n');h.flush();os.fsync(h.fileno())
    tmp.replace(f)
def read(f):
    d=json.loads(f.read_text())
    assert d['checksum']==sha(d['data'])
    return d['data']
def source(seed):
    d=json.loads((U/'ablation'/f'{seed}.json').read_text())
    assert d['complete'] and d['seed']==seed and len(d['rows'])==4 and d['checksum']==sha(d['rows'])
    return d
class Worker:
    def __init__(self,exe,n):
        self.p=subprocess.Popen([exe,'-test.run=^TestLoop333$','-test.timeout=3h'],
            env=dict(os.environ,LOOP333=str(n),GOMAXPROCS='4'),text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
        if n and n != "replay":
            self.info=self.recv()
            assert self.info['clients']==n and self.info['dense']==(n==11) and self.info['capacity']==9
            self.vk=fingerprint(self.info['key'])
            save(R/f'key-{self.vk}.json',self.info)
            print('setup',n,self.vk,self.info['constraints'],flush=True)
    def recv(self):
        for line in self.p.stdout:
            if line.startswith('P333 '):return json.loads(line[5:])
            print(line,flush=True)
        raise RuntimeError(f'worker stopped {self.p.wait()}')
    def call(self,**q):
        print(json.dumps(q),file=self.p.stdin,flush=True)
        return self.recv()
    def close(self):
        self.p.stdin.close()
        if self.p.wait():raise RuntimeError('worker failed')
def check_factors(worker, witness, *rows):
    """Recompute from training factors locally. Only public data goes to Verify."""
    expected = worker.call(state=rows[0]['state'], witness=witness)
    for row in rows:
        if expected != row['plan']:
            raise ValueError("replayed client or candidate factors differ from proof plan")

def pad(a):
    rank=len(a.a.rows)
    assert 8<=rank<=9 and all(len(b)==rank for b in a.b.rows)
    return dict(a=[x for row in a.a.rows for x in row]+[0]*((9-rank)*64),
                b=[v for row in a.b.rows for v in list(row)+[0]*(9-rank)])
def metadata(seed,j,k,ri,src):
    a=src['rows'][j-1]
    y=a['results']['adaptive']['layers'][k]
    assert a['round']==j and a['n']==COUNTS[j-1] and a['accepted']
    assert y['pass_a'] and y['pass_p'] and max(y['p'],y['a'])<=.002
    return dict(seed=seed,round=j,layer=k,n=a['n'],ri=ri,ro=y['rank'],capacity=9,
        target=y['hash'],binding=a['binding'],sketch=a['metrics'][k],
        source=src['checksum'],param=y['p'],act=y['a'])
def token(meta,prev,vk,commit):
    return sha(['p333-v1',meta,prev,vk,commit])
def validate(row,meta,prev,verifier):
    assert row['meta']==meta
    info=read(R/f"key-{row['vk']}.json")
    assert info['clients']==meta['n'] and info['capacity']==9 and info['dense']==(meta['n']==11)
    assert row['vk']==fingerprint(info['key'])
    st=token(meta,prev,row['vk'],row['commit'])
    assert row['state']==st and row['ok'] and min(row['gen_ms'],row['verify_ms'])>0
    assert row['digest']==fingerprint(row['proof']) and len(row['plan']['clients'])==meta['n']
    result=verifier.call(state=st,expected=row['commit'],key=info['key'],proof=row['proof'],plan=row['plan'])
    assert result['ok'] and all(result[x]==row[x] for x in ['state','digest','public_bytes','plan'])
    return sha([st,row['digest']])
def train_context(root):
    sys.path.insert(0,str(HERE.parent/'ablation'))
    import study as s
    path=Path(root)/'tiny-stories-1m'
    m,p,b,*_=s.joint_inputs(path,path/'TinyStoriesV2-GPT4-valid.txt',s.SOURCE,1,ranks=dict.fromkeys(LAYERS,8))
    cal,test,draws,manifest=s.windows(path)
    return s,m,p,b,cal,draws,manifest
def replay(ctx,seed,j,src,state):
    s,m,p,b,cal,draws,mf=ctx
    assert mf==src['manifest']
    for k,l in p.items():
        r=len(state[k].a.rows)
        l.a=s.torch.nn.Parameter(l.a.new_zeros(r,64))
        l.b=s.torch.nn.Parameter(l.b.new_zeros(64,r))
    n=COUNTS[j-1]
    clients=s.joint_terminals(m,p,b,state,draws[seed],j,participants=s.IDS[:n])
    old=src['rows'][j-1]
    assert sha({k:list(map(s.factors,clients[k])) for k in LAYERS})==old['binding']
    exact={k:s.np.mean(list(map(s.product,clients[k])),axis=0) for k in LAYERS}
    s.hidden(m,p,exact,cal)
    pending={};cases={}
    for k in LAYERS:
        t,x=s.sketch(p[k].input.flatten(0,1).numpy())
        assert sha([t,x.tolist()])==old['metrics'][k]
        total=sum(map(s.integer,clients[k]))
        for r in (8,9):
            a,z=s.candidates(exact[k],total,n,(t,x),r)['dual']
            if r==8:assert z==old['results']['dual']['layers'][k]
            if s.passes(z):break
        assert s.passes(z) and z==old['results']['adaptive']['layers'][k]
        pending[k]=a
        cases[k]=(dict(tail=t,x=x.ravel().tolist()),dict(clients=list(map(pad,clients[k])),candidate=pad(a)))
    return pending,cases
def main(exe,root=None):
    if not __debug__:raise RuntimeError('assertions required')
    ctx=train_context(root) if root else None
    seen=set()
    with ExitStack() as stack:
        @lru_cache(None)
        def get(n):
            print('worker',n,flush=True)
            w=Worker(exe,n);stack.callback(w.close)
            return w
        verifier=get(0)
        for seed in SEEDS:
            src=source(seed)
            state=None
            if ctx:
                for layer in ctx[2].values():
                    layer.a=ctx[0].torch.nn.Parameter(layer.a.new_zeros(8,64))
                    layer.b=ctx[0].torch.nn.Parameter(layer.b.new_zeros(64,8))
                state=ctx[0].joint_initial(seed,ctx[2])
            prev=sha(['p333',seed,src['manifest']])
            ranks=dict.fromkeys(LAYERS,8)
            for j,n in enumerate(COUNTS,1):
                f=R/f'{seed}-{j}.json'
                resumed=f.exists()
                if ctx:pending,cases=replay(ctx,seed,j,src,state)
                rows=read(f) if resumed else []
                if resumed:assert len(rows)==2
                for i,k in enumerate(LAYERS):
                    meta=metadata(seed,j,k,ranks[k],src)
                    if not resumed:
                        if not ctx:raise ValueError(f'missing {f}')
                        w=get(n)
                        opening,witness=cases[k]
                        opening=dict(**opening,salt='00'+secrets.token_hex(31))
                        commit=w.call(**opening)['commit']
                        st=token(meta,prev,w.vk,commit)
                        reply=w.call(state=st,expected=commit,witness=witness,**opening)
                        rows.append(dict(**reply,meta=meta,vk=w.vk,commit=commit))
                    row=rows[i]
                    if ctx:
                        check_factors(get('replay'), cases[k][1], row)
                    prev=validate(row,meta,prev,verifier)
                    assert row['digest'] not in seen
                    seen.add(row['digest'])
                    ranks[k]=meta['ro']
                if not resumed:save(f,rows)
                if ctx:state=pending
                print('checked' if resumed else 'verified',seed,j,len(seen),flush=True)
    assert len(seen)==96
if __name__=='__main__':main(*sys.argv[1:])
