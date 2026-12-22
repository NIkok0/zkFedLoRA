import sys, csv, json, torch, numpy as np
from pathlib import Path
from collections import defaultdict
from live_train import LAYERS,IDS,SCHEDULE,quantize,state_id,truncate
from run import joint_initial,joint_terminals,hidden,product
from dual import projections
from zkfedlora.tinystories_projection_bench import load_training_projections,projection_base
from zkfedlora.tinystories_alignment_long_horizon import digest_window
from zkfedlora.tinystories_aggregation_loop import STEPS
from zkfedlora.decoder_round_parallel_bench import sha256
if not __debug__: raise RuntimeError("enable input checks")
path=Path(sys.argv[1])
config=json.load(open('experiments/utility/crossover.json'))
manifest=Path('experiments/results/utility/cross_windows.csv')
assert sha256(manifest)==config['windows_sha256'] and STEPS==2
env=json.load(open('experiments/results/tinystories_alignment_long_horizon/environment.json'))
for k,f in zip(['dataset','checkpoint','tokenizer'],['TinyStoriesV2-GPT4-valid.txt','pytorch_model.bin','tokenizer.json']):
 assert sha256(path/f)==env[k+'_sha256']
model,tok,P,_=load_training_projections(path,1,LAYERS,ranks={k:8 for k in LAYERS})
bases={k:projection_base(p,65536) for k,p in P.items()}
stories=(path/'TinyStoriesV2-GPT4-valid.txt').read_text().split('<|endoftext|>')
D=defaultdict(list)
for row in csv.DictReader(manifest.open()):
 ids=tok.encode(stories[int(row['dataset_row'])].strip(),add_special_tokens=False)[32:41]
 key=row['client']
 assert digest_window(ids)==row['window_sha256'] and len(D[key])==int(row['slot'])
 D[key].append(ids)
assert len(D)==13 and all(len(x)==64 for x in D.values())
cal,test=[torch.tensor(D[k]) for k in ['cal','test']]
print('verified',len(D)*64)
def resize(k,r):
 p=P[k]
 if p.a.shape[0]!=r:
  p.a=torch.nn.Parameter(torch.zeros((r,64),dtype=torch.float64))
  p.b=torch.nn.Parameter(torch.zeros((64,r),dtype=torch.float64))
def audit(xs,y,tail,x):
 def mat(z):return np.array(z.b.rows,dtype=np.int64)@np.array(z.a.rows,dtype=np.int64)
 d=len(xs)*65536**2
 e=(len(xs)*mat(y)-sum(map(mat,xs))).astype(object)
 ss=sum((e**2).flat);xx=x.astype(object)
 tr=64*tail+sum((xx**2).flat)
 act=64*(tail*ss+sum(((xx@e)**2).flat))
 return (ss/d**2)**.5,(act/(tr*d**2))**.5,ss*250000<=d*d and act*250000<=tr*d*d
from joint import encode
from menu_chain import digest
from pool import Pool
from zkfedlora.tinystories_federated_bench import adapter_from_json
import secrets

POLICIES = ('fixed9','dual','svd')
FIELDS = ('seed policy round layer clients ri ro mode constraints domain '
          'param act gen verify size public_bytes start end binding commit state vk proof').split()


def padded(a):
    """Identical initial product and gradients in the eight active coordinates."""
    y = adapter_from_json(dict(a=np.pad(a.a.rows,((0,1),(0,0))).ravel().tolist(),
                               b=np.pad(a.b.rows,((0,0),(0,1))).ravel().tolist()),rank=9)
    assert np.array_equal(product(y),product(a))
    return y


def choose(policy, xs, t, tail, x):
    g = np.eye(64)*(tail/2**48)+(x/2**24).T@(x/2**24)
    g *= 64/np.trace(g)
    def score(y):
        e = product(y)-t
        return max(np.sum(e*e),np.sum(e*(g@e)))
    ranks = {'fixed9':[9], 'dual':[8,9], 'svd':[8,9,10]}[policy]
    for r in ranks:
        if policy=='svd' and r>8:
            y = truncate(t,r)
        else:
            y = min((truncate(t@v@v.T,r) for _,_,v in projections(t,g,r)),key=score)
        p,b,passed = audit(xs,y,tail,x)
        if passed:
            return y,p,b
    raise ValueError('double bound infeasible')


def chain(pool, slot, seed, policy, log, file):
    for k in P:
        resize(k,8)
    state = joint_initial(seed,P)
    if policy=='fixed9':
        state = {k:padded(v) for k,v in state.items()}
    draws = {i:D[str(i)][8*slot:8*slot+8] for i in IDS}
    head = 'genesis'
    for n,num in enumerate(SCHEDULE,1):
        start = state_id(state)
        for k in P:
            resize(k,state[k].a.shape[0])
        clients = joint_terminals(model,P,bases,state,draws,n,participants=IDS[:num])
        exact = {k:np.mean(list(map(product,v)),axis=0) for k,v in clients.items()}
        hidden(model,P,exact,cal)
        pending,cases,errors = {},{},{}
        for k,t in exact.items():
            a = P[k].input.flatten(0,1).numpy()
            tail,x = quantize(a.T@a/len(a))
            y,p,b = choose(policy,clients[k],t,tail,x)
            pending[k] = y
            errors[k] = p,b
            cases[k] = dict(tail=tail,x=x.ravel().tolist(),
                witness=dict(clients=list(map(encode,clients[k])),candidate=encode(y)))
        end = state_id(pending)
        binding = digest([seed,n,IDS[:num],start,end,cases])
        batch = []
        for k in LAYERS:
            ri,ro = state[k].a.shape[0],pending[k].a.shape[0]
            info,call,_ = pool.get(num,ri,ro)
            case = cases[k]
            opening = dict(salt='00'+secrets.token_hex(31),tail=case['tail'],x=case['x'])
            commit = call(mode='register',**opening)['commit']
            token = digest(['variable-v1',seed,policy,n,k,num,ri,ro,binding,info['mode'],info['vk'],commit,head])
            reply = call(mode=info['mode'],state=token,expected=commit,witness=case['witness'],**opening)
            if not reply['ok'] or reply['state']!=token or reply['vk']!=info['vk']:
                raise ValueError('verification or authorization failed')
            head = digest([token,reply['proof']])
            batch.append([seed,policy,n,k,num,ri,ro,info['mode'],info['constraints'],info['domain'],
                          *errors[k],reply['gen'],reply['verify'],reply['size'],reply['public_bytes'],
                          start,end,binding,commit,token,info['vk'],reply['proof']])
        log.writerows(batch)
        file.flush()
        state = pending
        print(seed,policy,n,[round(row[12]) for row in batch],flush=True)


def run(pool):
    out = Path(sys.argv[3])
    out.mkdir(mode=0o700)
    with (out/'proofs.csv').open('w') as f:
        log = csv.writer(f)
        log.writerow(FIELDS)
        jobs = [(v['slot'],seed) for v in config['entries'] for seed in v['failed']]
        for j,(slot,seed) in enumerate(jobs):
            for policy in POLICIES[j:]+POLICIES[:j]:
                chain(pool,slot,seed,policy,log,f)
    with (out/'setup.csv').open('w') as f:
        cols = 'clients rank out mode constraints domain compile setup vk'.split()
        writer = csv.DictWriter(f,cols)
        writer.writeheader()
        for (num,_,_),(info,_,_) in pool.workers.items():
            writer.writerow(dict(clients=num,**info))


if __name__=='__main__':
    workers = Pool(sys.argv[2])
    try:
        run(workers)
    finally:
        workers.close()
