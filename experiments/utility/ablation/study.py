"""P3.3.2 matched client updates, numerical study only."""
from pathlib import Path
import csv,json,sys,time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run import SOURCE,joint_inputs,joint_initial,joint_terminals,hidden,product,reference,effects,LAYERS
from zkfedlora.tinystories_alignment_long_horizon import digest_window
from numerics import ARMS, candidates, factors, integer, passes, sha, sketch
from transformers import AutoTokenizer

U=SOURCE.parent/'utility'
OUT=U/'ablation'
OUT.mkdir(exist_ok=True)
SEEDS=range(33201,33213)
IDS=range(7,29,2)
SCHEDULE=(4,11,4,11)
def dump(f,d):
    tmp=f.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,sort_keys=True,allow_nan=False)+'\n')
    tmp.replace(f)
def windows(path):
    used=set(); seen=set()
    for f in [SOURCE/'data_windows.csv']+[U/(k+'_windows.csv') for k in 'fresh loop horizon joint frontier live cross'.split()]:
        with f.open() as h:
            for r in csv.DictReader(h):
                used.add(int(r['dataset_row']));seen.add(r['window_sha256'])
    stories=(path/'TinyStoriesV2-GPT4-valid.txt').read_text().split('<|endoftext|>')
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    order=iter(np.random.default_rng(33200).permutation(len(stories)).tolist())
    records=[]
    def batch(s,c,size):
        a=[]
        for i in order:
            if i in used:continue
            ids=tok.encode(stories[i].strip(),add_special_tokens=False)[32:41]
            if len(ids)!=9:continue
            digest=digest_window(ids)
            if digest in seen:continue
            seen.add(digest)
            records.append([s,c,len(a),i,digest]);a.append(ids)
            if len(a)==size:return a
        raise RuntimeError('insufficient disjoint data')
    cal,test=[torch.tensor(batch(0,k,64)) for k in ('cal','test')]
    draws={s:{c:batch(s,c,8) for c in IDS} for s in SEEDS}
    f=OUT/'windows.csv'
    body='seed,client,slot,dataset_row,window_sha256\n'+''.join(','.join(map(str,r))+'\n' for r in records)
    if f.exists():assert f.read_text()==body
    else:f.write_text(body)
    return cal,test,draws,sha(records)

def study(s,model,proj,bases,cal,test,draws,manifest):
    f=OUT/f'{s}.json'
    state=joint_initial(s,proj)
    d=dict(seed=s,manifest=manifest,rows=[])
    if f.exists():
        old=json.loads(f.read_text())
        assert old['manifest']==manifest and old['seed']==s and old['checksum']==sha(old['rows'])
        if old['complete']:return
        # Restore from deterministic replay, without persisting model tensors.
        d=old
    for j,n in enumerate(SCHEDULE,1):
        for k,p in proj.items():
            rank=len(state[k].a.rows)
            p.a=torch.nn.Parameter(p.a.new_zeros(rank,64))
            p.b=torch.nn.Parameter(p.b.new_zeros(64,rank))
        clients=joint_terminals(model,proj,bases,state,draws,j,participants=IDS[:n])
        binding=sha({k:list(map(factors,clients[k])) for k in LAYERS})
        exact={k:np.mean(list(map(product,clients[k])),axis=0) for k in LAYERS}
        hidden(model,proj,exact,cal)
        arms={k:{} for k in ARMS}
        elapsed=[];metrics={}
        for k in LAYERS:
            t,x=sketch(proj[k].input.flatten(0,1).numpy())
            metrics[k]=sha([t,x.tolist()])
            total=sum(map(integer,clients[k]))
            for r in range(8,13):
                start=time.perf_counter()
                options=candidates(exact[k],total,n,(t,x),r)
                elapsed.append([k,r,time.perf_counter()-start])
                if r==8:
                    for key,item in options.items():arms[key][k]=item
                if passes(options['dual'][1]):
                    arms['adaptive'][k]=options['dual']
                    break
        ok=len(arms['adaptive'])==2
        row=dict(round=j,n=n,binding=binding,metrics=metrics,search=elapsed,accepted=ok,results={})
        if j<=len(d['rows']):
            prev=d['rows'][j-1]
            assert prev['binding']==binding and prev['metrics']==metrics and prev['accepted']==ok
            for key,z in prev['results'].items():
                assert z['layers']=={k:v[1] for k,v in arms[key].items()}
        else:
            h=hidden(model,proj,exact,test)
            ref=reference(model,h,test)
            row['exact_nll']=ref[2]
            cache={}
            for key,pair in arms.items():
                if len(pair)<2:continue
                hashes=tuple(pair[k][1]['hash'] for k in LAYERS)
                if hashes not in cache:
                    alt=hidden(model,proj,{k:product(v[0]) for k,v in pair.items()},test)
                    cache[hashes]=effects(model,alt-h,ref)
                kl,delta=cache[hashes]
                row['results'][key]=dict(layers={k:v[1] for k,v in pair.items()},kl=kl,delta=delta,nll=ref[2]+delta)
            del ref
            d['rows'].append(row)
            d.update(complete=(j==4 or not ok),checksum=sha(d['rows']))
            dump(f,d)
            print(s,j,ok,[x[1] for x in elapsed],flush=True)
        if not ok:break
        state={k:v[0] for k,v in arms['adaptive'].items()}

if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    path=Path(sys.argv[1])/'tiny-stories-1m'
    model,proj,bases,*_=joint_inputs(path,path/'TinyStoriesV2-GPT4-valid.txt',SOURCE,1,ranks=dict.fromkeys(LAYERS,8))
    cal,test,draws,manifest=windows(path)
    for seed in SEEDS:study(seed,model,proj,bases,cal,test,draws[seed],manifest)
