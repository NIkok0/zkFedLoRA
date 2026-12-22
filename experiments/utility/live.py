"""P3.2.20: four live, independent runs sharing cached preprocessing and keys."""
from contextlib import ExitStack
import csv
import os
from pathlib import Path
import secrets
import subprocess
import sys
from time import perf_counter

from cost import BASE,FIELDS,MODES,records,save,structure
from live_train import CONFIG,HEADER,LAYERS,RANK,SEED,SCHEDULE,digest,prepare,train
from online import Worker,check
from relative import PRED,predict,training

SHAPES = tuple(map(tuple,CONFIG['shapes']))
POLICIES = CONFIG['policies']
PROOF = ('policy round clients layer inputs mode vk domain constraints commit state proof '
         'size public_bytes gen verify').split()


def plan(folder):
    rows = [r for s in SHAPES for r in records(folder/('cost_%d_%d_%d.csv'%s))]
    table,labels = training()
    for key,v in structure(rows,SHAPES).items():
        if key in table and table[key]!=v:
            raise ValueError('previously scanned shape differs')
        table[key] = v
    save(folder,'live_features.csv',FIELDS,(r.values() for r in rows))
    save(folder,'live_plan.csv',PRED,[predict(table,labels,s) for s in SHAPES])


class Resident(Worker):
    def __init__(self,path,n,stack,table):
        self.p = subprocess.Popen([str(path),'-test.run=^TestOnlineWorker$','-test.timeout=90m'],
            env=dict(os.environ,ONLINE_WORKER='1',LIVE_CLIENTS=str(n)),text=True,
            stdin=subprocess.PIPE,stdout=subprocess.PIPE)
        stack.callback(self.close)
        self.info = {}
        for m in MODES:
            item = self.receive()
            v = table[(64,RANK,n),m]
            if (item['mode']!=m or item['rank']!=RANK or
                any(item[k]!=v[k] for k in ('constraints','domain'))):
                raise ValueError('unexpected worker')
            self.info[m] = item
            print('ready',n,m,flush=True)


def select(plan,policy,count):
    if policy not in POLICIES:
        raise ValueError('unknown policy')
    return policy if policy in MODES else plan[count][policy]


def token(policy,n,count,k,inputs,mode,vk,commit,head,seed=SEED):
    return digest(['live-v1',seed,policy,n,count,k,inputs,mode,vk,commit,head])


class Gate:
    def __init__(self,policy,workers,salts,plan,log,*,seed=SEED):
        self.seed = seed
        self.policy,self.workers,self.salts,self.plan,self.log = policy,workers,salts,plan,log
        self.last,self.done,self.head = None,0,'genesis'

    def __call__(self,n,count,start,end,binding,cases):
        if (n!=self.done+1 or count!=SCHEDULE[n-1] or
            (self.last is not None and self.last!=start)):
            raise ValueError('discontinuous state')
        mode = select(self.plan,self.policy,count)
        worker = self.workers[count]
        info = worker.info[mode]
        head = self.head
        batch = []
        for k in LAYERS:
            case = cases[k]
            opening = dict(salt=self.salts[n,k],tail=case['tail'],x=case['x'])
            commit = worker.request(mode='register',**opening)['commit']
            state = token(self.policy,n,count,k,binding,mode,info['vk'],commit,head,self.seed)
            reply = worker.request(mode=mode,state=state,expected=commit,witness=case['witness'],**opening)
            check(reply,state,info['vk'])
            head = digest([state,reply['proof']])
            batch.append((self.policy,n,count,k,binding,mode,info['vk'],info['domain'],
                          info['constraints'],commit,state,reply['proof'],reply['size'],
                          reply['public_bytes'],reply['gen'],reply['verify']))
        self.log.writerows(batch)
        self.head,self.last,self.done = head,end,n


def run(root,path,out):
    out.mkdir(mode=0o700)
    table = structure(records(BASE/'live_features.csv'),SHAPES)
    decisions = {int(r['clients']):r for r in records(BASE/'live_plan.csv')}
    salts = {(n,k):'00'+secrets.token_hex(31) for n in range(1,len(SCHEDULE)+1) for k in LAYERS}
    with ExitStack() as stack:
        start = perf_counter()
        workers = {s[2]:Resident(path,s[2],stack,table) for s in SHAPES}
        setup = perf_counter()-start
        context = prepare(root,out)
        logs = []
        for name,header in [('live_proofs',PROOF),('live_rounds',HEADER)]:
            f = stack.enter_context((out/f'{name}.csv').open('x',newline='',buffering=1))
            log = csv.writer(f,lineterminator='\n')
            log.writerow(header)
            logs.append(log)
        totals = []
        for policy in POLICIES:
            gate = Gate(policy,workers,salts,decisions,logs[0])
            start = perf_counter()
            for row in train(context,policy,gate):
                logs[1].writerow(row)
                print(policy,row[1],row[2],row[7],flush=True)
            totals.append((policy,gate.done,gate.head,perf_counter()-start,setup))
            save(out,'live_runs.csv','policy rounds head wall_s shared_setup_s'.split(),totals)


if __name__=='__main__':
    if sys.argv[1]=='plan':
        plan(Path(sys.argv[2]))
    else:
        run(*map(Path,sys.argv[1:]))
