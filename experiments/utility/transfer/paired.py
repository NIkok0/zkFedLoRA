"""Two paths for the same authorized products, public verification without torch."""
import sys,os,subprocess,secrets,json,base64
from pathlib import Path
from contextlib import ExitStack
from functools import lru_cache
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'verified'))
from loop import Worker as Prior,read,save,sha,fingerprint,check_factors
R=HERE.parents[1]/'results/utility/transfer'
R.mkdir(exist_ok=True,parents=True)
MODELS={64:['neo','b64'],128:['b128'],256:['b256']}
SEEDS=range(33401,33404)
LAYERS=['out_proj','v_proj']
MODES=['dense','shared']

class Worker(Prior):
    def __init__(self,exe,d,mode):
        self.p=subprocess.Popen([exe,'-test.run=^TestLoop333$','-test.timeout=2h'],
             env=dict(os.environ,LOOP333='2' if mode else '0',DENSE334=str(int(mode=='dense')),GOMAXPROCS='4'),
             text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
        if mode:
            self.info=self.recv()
            assert self.info['clients']==self.info['capacity']==2 and self.info['dense']==(mode=='dense')
            self.info['width']=d
            self.vk=fingerprint(self.info['key'])
            save(R/f'key-{self.vk}.json',self.info)
            print('setup',d,mode,self.info['constraints'],self.info['setup'],flush=True)

def order(seed,j,k):
    return MODES if (seed+j+LAYERS.index(k))%2==0 else MODES[::-1]
def make_statement(meta,prev,k,commit):
    return sha(['p334',meta,prev,k,commit])
def checkpair(v,rows,meta,prev,k):
    assert [r['mode'] for r in rows]==order(meta['seed'],meta['round'],k)
    assert rows[0]['plan']==rows[1]['plan'] and rows[0]['commit']==rows[1]['commit']
    st=make_statement(meta,prev,k,rows[0]['commit'])
    for r in rows:
        key=read(R/f"key-{r['vk']}.json")
        assert key['width']==meta['width'] and fingerprint(key['key'])==r['vk']
        assert key['capacity']==key['clients']==len(r['plan']['clients'])==2
        assert key['dense']==(r['mode']=='dense') and r['state']==st and r['ok']
        assert r['digest']==fingerprint(r['proof']) and min(r['gen_ms'],r['verify_ms'])>0
        z=v.call(state=st,expected=r['commit'],plan=r['plan'],key=key['key'],proof=r['proof'])
        assert z['ok'] and z['digest']==r['digest'] and z['public_bytes']==r['public_bytes']
    return sha([st,*[r['digest'] for r in rows]])

def chain(name,d,seed,base,get):
    prev=sha(['transfer',name,seed])
    if base:
        from federate import trajectory
        stream=trajectory(base,d,seed)
    for j in (1,2):
        f=R/f'{name}-{seed}-{j}.json'
        existing=f.exists()
        if existing:
            record=read(f)
            m=record['meta']
        if base:
            number,metrics,cases,utility=next(stream)
            assert number==j
            fresh=dict(seed=seed,model=name,width=d,round=j,weights=base[3]['weights'],
                params=base[3]['params'],metrics=metrics,utility=utility,binding=sha(cases))
            if existing:assert fresh==m
            else:m=fresh
        elif not existing:raise ValueError(f'missing checkpoint {f}')
        assert (m['seed'],m['model'],m['width'],m['round'])==(seed,name,d,j)
        if name!='neo':assert m['weights']==json.loads((R/f'base{d}.json').read_text())['weights']
        if not all(x['ok'] for x in m['metrics'].values()):
            if not existing:save(f,dict(meta=m,rejected=True))
            else:assert record['rejected']
            print('rejected',name,seed,j,flush=True)
            return
        assert all(0<=x['param']<=.002 and 0<=x['act']<=.002 for x in m['metrics'].values())
        pairs={}
        for k in LAYERS:
            if existing:rows=record['pairs'][k]
            else:
                for mode in MODES:get(mode)
                q=dict(cases[k],salt='00'+secrets.token_hex(31))
                witness=q.pop('witness')
                commit=get('shared').call(**q)['commit']
                st=make_statement(m,prev,k,commit)
                rows=[]
                for mode in order(seed,j,k):
                    w=get(mode)
                    result=w.call(state=st,expected=commit,witness=witness,**q)
                    rows.append(dict(**result,vk=w.vk,commit=commit,mode=mode))
            if base:
                check_factors(get('replay'), cases[k]['witness'], *rows)
            prev=checkpair(get(None),rows,m,prev,k)
            pairs[k]=rows
        if existing:assert prev==record['head']
        else:save(f,dict(meta=m,pairs=pairs,head=prev))
        print('checked' if existing else 'verified',name,seed,j,flush=True)

def main(bins,train):
    if train:
        import federate as ft
        ft.torch.set_num_threads(1)
        data=ft.corpus()
    for d,names in MODELS.items():
        with ExitStack() as stack:
            @lru_cache(None)
            def get(mode):
                print('worker',d,mode,flush=True)
                exe=Path(bins)/f'w{d}'
                w=Prior(exe, 'replay') if mode=='replay' else Worker(exe,d,mode)
                stack.callback(w.close)
                return w
            for name in names:
                base=ft.load_base(name,d,data) if train else None
                for seed in SEEDS:chain(name,d,seed,base,get)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    assert sys.argv[2] in ('train','check')
    main(sys.argv[1],sys.argv[2]=='train')
