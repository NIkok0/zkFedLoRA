"""P3.2.14 synchronous resident Groth16 proof gate, local experiment only."""
import csv
from contextlib import ExitStack
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
from time import perf_counter

from activation_inputs import quantize
from activation_stats import records
from analyze import save
from closed_loop import state_id,LAYERS
from constrained import BASE
from frontier import Selector,SEEDS
from frontier_stats import read
import horizon
import joint
from joint_proof import pad
from menu_chain import digest

TRIALS = (32801,32803,32810)
POLICIES = ('legacy','selector')
MODES = ('private','private_joint')
FIELDS = 'seed policy round layer start end input_rank output_rank rank mode domain constraints vk commit state proof size gen verify gate_ms'.split()


def profiles():
    values = {(int(r['rank']),r['mode']):r for r in records(BASE/'fused_summary.csv')
              if r['rank'] in ('5','6') and r['mode'] in MODES}
    if set(values)!={(c,m) for c in (5,6) for m in MODES}:
        raise ValueError('missing private calibration')
    return values


def choose(costs,policy,r,o):
    if policy not in POLICIES or not (4<=r<=6 and 4<=o<=6):
        raise ValueError('uncalibrated policy or rank')
    cap = max(5,r,o)
    def price(mode):
        row = costs[cap,mode]
        return int(row['domain']),float(row['median_prove_ms']),int(row['msm_points'])
    return cap,'private' if policy=='legacy' else min(MODES,key=price)


class Worker:
    def __init__(self,path,cap,costs,stack):
        self.p = subprocess.Popen([str(path),'-test.run=^TestOnlineWorker$','-test.timeout=60m'],
            env=dict(os.environ,ONLINE_WORKER='1'),text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
        stack.callback(self.close)
        self.info = {}
        for mode in MODES:
            data = self.receive()
            if data['mode']!=mode or data['rank']!=cap or any(
                data[k]!=int(costs[cap,mode][k]) for k in ('domain','constraints')):
                raise ValueError('build differs from calibration')
            self.info[mode] = data
            print('ready',cap,mode,data['domain'],flush=True)

    def close(self):
        self.p.stdin.close()
        result = self.p.stdout.read()
        if self.p.wait()!=0:
            raise RuntimeError(result[-500:])

    def receive(self):
        for line in self.p.stdout:
            if line.startswith('ONLINE '):
                return json.loads(line[7:])
            print(line.rstrip(),flush=True)
        raise RuntimeError('worker stopped')

    def request(self,**args):
        self.p.stdin.write(json.dumps(args)+'\n')
        self.p.stdin.flush()
        return self.receive()


def check(response,state,vk):
    if (response['ok'] is not True or response['state']!=state or response['vk']!=vk
        or response['size']!=196 or len(bytes.fromhex(response['proof']))!=32):
        raise ValueError('verification gate refused the update')


class Gate(Selector):
    def solve_layer(self,k,t,c):
        tail,x = quantize(c)
        self.metrics[k] = dict(tail=tail,x=x.flatten().tolist())
        return super().solve_layer(k,t,c)

    def finish(self,n,pending,accepted):
        if not super().finish(n,pending,accepted):
            raise ValueError('numerical rejection')
        start,end = state_id(self.before),state_id(pending)
        if start!=self.last or n!=self.done+1:
            raise ValueError('noncontiguous replay')
        head = self.head
        results = []
        for k in LAYERS:
            clock = perf_counter()
            r,o = self.before[k].a.shape[0],pending[k].a.shape[0]
            cap,mode = choose(self.costs,self.policy,r,o)
            worker = self.workers[cap]
            info = worker.info[mode]
            version = (k,0 if k=='v_proj' else n)
            opening = dict(self.metrics[k],salt=self.salts[version])
            if version not in self.approved:
                self.approved[version] = worker.request(mode='register',**opening)['commit']
            commit = self.approved[version]
            witness = dict(clients=[pad(joint.encode(c),cap) for c in self.clients[k]],
                           candidate=pad(joint.encode(pending[k]),cap))
            state = digest(['online-v1',self.seed,self.policy,n,k,start,end,r,o,cap,mode,
                            info['vk'],commit,head])
            reply = worker.request(mode=mode,state=state,expected=commit,witness=witness,**opening)
            check(reply,state,info['vk'])
            head = digest([state,reply['proof']])
            results.append((self.seed,self.policy,n,k,start,end,r,o,cap,mode,info['domain'],
                info['constraints'],info['vk'],commit,state,reply['proof'],reply['size'],
                reply['gen'],reply['verify'],(perf_counter()-clock)*1000))
        self.head,self.last,self.done = head,end,n
        self.log.writerows(results)
        if n%8==0:
            print(self.seed,self.policy,n,flush=True)
        return True


def run(root,tools,out):
    import torch
    from run import SOURCE,joint_inputs
    costs = profiles()
    history = read(BASE)
    out.mkdir(mode=0o700)
    path = root/'tiny-stories-1m'
    draws,cal,test = horizon.windows(path,out,seeds=SEEDS,split=32800,offset=32,
                            exclude=(BASE/'horizon_windows.csv',BASE/'joint_windows.csv'))
    if (out/'horizon_windows.csv').read_bytes()!=(BASE/'frontier_windows.csv').read_bytes():
        raise ValueError('split')
    totals = []
    with ExitStack() as stack:
        workers = {r:Worker(tools/f'worker{r}',r,costs,stack) for r in (5,6)}
        f = stack.enter_context((out/'online.csv').open('x',newline=''))
        log = csv.writer(f,lineterminator='\n')
        log.writerow(FIELDS)
        for i,s in enumerate(TRIALS):
            salts = {(k,n):'00'+secrets.token_hex(31) for k in LAYERS for n in range(33)}
            for policy in POLICIES[::(-1 if i%2 else 1)]:
                work = out/f'{s}-{policy}'
                work.mkdir(mode=0o700)
                model,proj,bases,*_ = joint_inputs(path,path/'TinyStoriesV2-GPT4-valid.txt',SOURCE,1)
                horizon.CONTEXT = model,proj,bases,draws,torch.tensor(cal),torch.tensor(test),work
                gate = Gate(s,'aware',work)
                gate.policy,gate.costs,gate.workers,gate.log = policy,costs,workers,log
                gate.salts,gate.metrics,gate.approved = salts,{},{}
                gate.last,gate.done,gate.head = history[s,'aware'][0]['start'],0,'genesis'
                start = perf_counter()
                actual = horizon.worker((s,'aware'),audit=gate,solver=gate.solve_layer)
                elapsed = perf_counter()-start
                f.flush()
                for row,old in zip(actual,history[s,'aware'],strict=True):
                    if row[2:14]!=tuple(old[k] for k in horizon.HEADER[2:14]):
                        raise ValueError('trajectory mismatch')
                totals.append((s,policy,gate.done,elapsed,actual[-1][horizon.HEADER.index('nll')],gate.head))
                save(out,'online_runs.csv','seed policy rounds wall_s nll head'.split(),totals)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
