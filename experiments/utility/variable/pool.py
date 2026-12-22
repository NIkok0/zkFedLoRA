"""Resident test-only Groth16 workers keyed by client count and both ranks."""
import json, os, subprocess, tempfile
from pathlib import Path

class Pool:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.workers = {}
        self.records = {}
        self.cache = tempfile.TemporaryDirectory(dir=self.directory)

    def get(self, n, ri, ro):
        shape = n,ri,ro
        if shape in self.workers:
            self.workers[shape] = self.workers.pop(shape)
            return self.workers[shape]
        if len(self.workers)>=3:
            _,_,old = self.workers.pop(next(iter(self.workers)))
            old.stdin.close()
            if old.wait():
                raise RuntimeError('eviction failed')
        mode = 'shared' if n == 4 else 'dense'
        proc = subprocess.Popen([str(self.directory/f'r{ri}'),'-test.run=^TestOnlineWorker$','-test.timeout=2h'],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,
            env=dict(os.environ, ONLINE_WORKER='1', LIVE_CLIENTS=str(n),
                     VARIABLE_CACHE=str(Path(self.cache.name)/f'{n}-{ri}-{ro}'),
                     VARIABLE_RELOAD=str(int(shape in self.records)),VARIABLE_OUTPUT=str(ro), VARIABLE_MODE=mode))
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
        original = self.records.setdefault(shape,info)
        if any(original[k]!=info[k] for k in ('domain','constraints','vk')):
            raise ValueError('cache mismatch')
        print('ready' if info is original else 'reloaded',n,info,flush=True)
        self.workers[shape] = info,call,proc
        return self.workers[shape]

    def close(self):
        for _,_,proc in self.workers.values():
            proc.stdin.close()
        codes = [proc.wait() for _,_,proc in self.workers.values()]
        self.cache.cleanup()
        if any(codes):
            raise RuntimeError(codes)
