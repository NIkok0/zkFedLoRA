"""Resident test-only Groth16 workers keyed by client count and both ranks."""
import json, os, subprocess
from pathlib import Path

class Pool:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.workers = {}

    def get(self, n, ri, ro):
        shape = n,ri,ro
        if shape in self.workers:
            return self.workers[shape]
        mode = 'shared' if n == 4 else 'dense'
        proc = subprocess.Popen([str(self.directory/f'r{ri}'),'-test.run=^TestOnlineWorker$','-test.timeout=2h'],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,
            env=dict(os.environ, ONLINE_WORKER='1', LIVE_CLIENTS=str(n),
                     VARIABLE_OUTPUT=str(ro), VARIABLE_MODE=mode))
        def call(**args):
            if args:
                print(json.dumps(args),file=proc.stdin,flush=True)
            for line in proc.stdout:
                if line.startswith('ONLINE '):
                    return json.loads(line[7:])
                print(line.strip(),flush=True)
            raise RuntimeError((shape,proc.wait()))
        info = call()
        if (info['rank'],info['out'],info['mode']) != (ri,ro,mode):
            raise ValueError(info)
        print('ready',n,info,flush=True)
        self.workers[shape] = info,call,proc
        return self.workers[shape]

    def close(self):
        for _,_,proc in self.workers.values():
            proc.stdin.close()
        for _,_,proc in self.workers.values():
            if proc.wait():
                raise RuntimeError('worker failed')
