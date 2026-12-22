"""P3.2.21 randomised Williams crossover on disjoint TinyStories training windows."""
from contextlib import ExitStack
import csv
import json
from hashlib import sha256
from pathlib import Path
import random
import secrets
import sys
from time import perf_counter

from cost import BASE,records,structure
from live import Gate,Resident,PROOF,SHAPES,POLICIES
from live_train import HEADER,LAYERS,SCHEDULE,prepare,train

PLAN = Path(__file__).with_name('crossover.json')
SPLIT = 34100
ORDER = 34121
BLOCK = 4
N = 2*BLOCK
RUN = 'policy rounds head wall_s shared_setup_s'.split()


def orders():
    rng = random.Random(ORDER)
    for _ in range(2):
        labels = rng.sample(POLICIES,4)
        for row in rng.sample(range(4),4):
            yield [labels[(row+i)%4] for i in (0,1,3,2)]


def context(root,out):
    return prepare(root,out,split=SPLIT,exclude=(BASE/'live_windows.csv',))


def subset(data,i):
    m,p,b,d,c,t = data
    draws = {k:v[8*i:8*i+8] for k,v in d.items()}
    if any(len(x)!=8 for x in draws.values()):
        raise ValueError('missing training windows')
    return m,p,b,draws,c,t


def screen(data):
    for i,order in enumerate(orders()):
        failed = []
        for seed in range(SPLIT+1+i,SPLIT+101,N):
            try:
                list(train(subset(data,i),'screen',lambda *a:None,seed=seed))
            except ValueError as e:
                if str(e)!='no feasible rounded candidate':
                    raise
                failed.append(seed)
                continue
            yield dict(slot=i,seed=seed,failed=failed,order=order)
            break
        else:
            raise ValueError('no feasible seed in slot')


def schedule():
    cfg = json.loads(PLAN.read_text())
    for i,(entry,order) in enumerate(zip(cfg['entries'],orders(),strict=True)):
        seeds = [*entry['failed'],entry['seed']]
        if (entry['slot']!=i or order!=entry['order'] or
            seeds!=list(range(SPLIT+1+i,entry['seed']+1,N)) or entry['seed']>SPLIT+100):
            raise ValueError('schedule drift')
    return cfg['entries']


def run(root,path,out):
    out.mkdir(mode=0o700)
    entries = schedule()
    table = structure(records(BASE/'live_features.csv'),SHAPES)
    decisions = {int(r['clients']):r for r in records(BASE/'live_plan.csv')}
    data = context(root,out)
    if sha256((out/"horizon_windows.csv").read_bytes()).hexdigest()!=json.loads(PLAN.read_text())["windows_sha256"]:
        raise ValueError("window drift")
    with ExitStack() as stack:
        start = perf_counter()
        workers = {s[2]:Resident(path,s[2],stack,table) for s in SHAPES}
        setup = perf_counter()-start
        logs = []
        for name,header in [('proofs',PROOF),('rounds',HEADER),('runs',RUN)]:
            f = stack.enter_context((out/f'cross_{name}.csv').open('x',newline='',buffering=1))
            logs.append(csv.writer(f,lineterminator='\n'))
            logs[-1].writerow(['seed','period',*header])
        for entry in entries:
            seed = entry['seed']
            ctx = subset(data,entry['slot'])
            salts = {(n,k):'00'+secrets.token_hex(31) for n in range(1,len(SCHEDULE)+1) for k in LAYERS}
            for period,policy in enumerate(entry['order'],1):
                prefix = [seed,period]
                class Log:
                    def writerows(self,batch):
                        logs[0].writerows([*prefix,*row] for row in batch)
                gate = Gate(policy,workers,salts,decisions,Log(),seed=seed)
                start = perf_counter()
                for row in train(ctx,policy,gate,seed=seed):
                    logs[1].writerow([*prefix,*row])
                elapsed = perf_counter()-start
                logs[2].writerow([*prefix,policy,gate.done,gate.head,elapsed,setup])
                print(seed,period,policy,round(elapsed,2),flush=True)


if __name__=='__main__':
    if sys.argv[1]=='screen':
        root,out = map(Path,sys.argv[2:])
        out.mkdir(mode=0o700)
        print(json.dumps(list(screen(context(root,out))),indent=2))
    else:
        run(*map(Path,sys.argv[1:]))
