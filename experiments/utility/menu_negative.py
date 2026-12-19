"""Exercise the CLI on altered public inputs and mismatched valid proof files."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from analyze import save
from menu_chain import PRIMARY,write,command,BOUND


def checks(menu,root,temp):
    # Use an independently generated valid proof as the control for each case.
    for n,layer,capacity in ((2,'out',5),(14,'v',6),(19,'v',6)):
        d = root/f'{PRIMARY}-{n}-{layer}_proj-adaptive'
        tool = menu/f'r{capacity}'
        vk = menu/f'k{capacity}'/'vk.bin'
        receipt,plan,candidate,p = [d/name for name in ('receipt.json','plan.json','candidate.json','proof.bin')]
        args = [tool,'verify-aggregation-error',vk]
        _,log = command(*args,receipt,plan,candidate,p)
        if 'ACCEPT AGGREGATION ERROR' not in log:
            raise ValueError(log)
        def reject(test,reason,*inputs):
            proc = subprocess.run([*args,*inputs],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            if proc.returncode<=0 or reason not in proc.stdout or 'ACCEPT AGGREGATION ERROR' in proc.stdout:
                raise ValueError((test,proc.stdout))
            return n,layer,capacity,test,reason
        changed = json.loads(candidate.read_text())
        changed['a'][0] += 1
        bad = write(temp/'changed.json',changed)
        yield reject('candidate','authorized candidate',receipt,plan,bad,p)
        other = root/f'{PRIMARY}-{n}-{layer}_proj-fixed8'/'proof.bin'
        yield reject('other_capacity','invalid aggregation error proof',receipt,plan,candidate,other)
        other = root/f'{PRIMARY}-{n-1}-{layer}_proj-adaptive'/'proof.bin'
        yield reject('prior_proof','invalid aggregation error proof',receipt,plan,candidate,other)
        changed = json.loads(receipt.read_text())
        changed['state_digest'] = '01'*32
        altered = write(temp/'receipt.json',changed)
        yield reject('receipt','audited round receipt',altered,plan,candidate,p)
        newplan = temp/f'plan-{n}.json'
        command(tool,'plan-aggregation-error',altered,candidate,1,1,1,1,BOUND,newplan)
        yield reject('replanned_state','invalid aggregation error proof',altered,newplan,candidate,p)


if __name__=='__main__':
    menu,root = map(Path,sys.argv[1:])
    with TemporaryDirectory() as temp:
        rows = list(checks(menu,root,Path(temp)))
    save(root,'menu_negative.csv',['round','layer','capacity','test','reason'],rows)
