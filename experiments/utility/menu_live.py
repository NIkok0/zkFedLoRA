"""Replay archived proofs before releasing each round."""
from pathlib import Path
import sys
from time import perf_counter

from analyze import save
from closed_loop import state_id
from frontier import Selector,SEEDS
import horizon
import joint
from menu_chain import LAYERS,MODES,PRIMARY,proof,digest
from menu_stats import load,validate,read,BASE


class Gate(Selector):
    def __init__(self,mode,menu,archive,out,history,records):
        super().__init__(PRIMARY,'aware',out)
        self.arm,self.menu,self.archive = mode,menu,archive
        self.history,self.records = history,records
        self.prev = 'genesis'
        self.timings = []

    def finish(self,n,pending,accepted):
        if not super().finish(n,pending,accepted):
            raise ValueError('failed numerical gate')
        t = perf_counter()
        expected = self.history[n-1]
        if (state_id(self.before),state_id(pending))!=(expected['start'],expected['end']):
            raise ValueError('training mismatch')
        cases = {k:dict(before=joint.encode(self.before[k]),candidate=joint.encode(pending[k]),
                        clients=list(map(joint.encode,self.clients[k]))) for k in LAYERS}
        head = self.prev
        archived_ms = 0.
        for k in LAYERS:
            rec = self.records[n,k,self.arm]
            link = digest([head,cases])
            r,o,cap,token,_,_,_,size,pin,proof_hash = proof(
                self.menu,self.archive,PRIMARY,n,k,self.arm,cases[k],link,check=True)
            if (token,pin,proof_hash,size)!=(rec['round_state'],rec['vk_sha256'],
                                           rec['proof_sha256'],int(rec['proof_bytes'])):
                raise ValueError('unexpected receipt, key or proof')
            archived_ms += float(rec['prove_ms'])
            head = digest([token,proof_hash])
        self.prev = head
        self.timings.append((n,(perf_counter()-t)*1000,archived_ms))
        return True


def run(root,menu,archive,out):
    import torch
    from run import SOURCE,joint_inputs
    rows = load(archive)
    validate(rows)
    records = {(int(r['round']),r['layer'],r['mode']):r for r in rows if int(r['seed'])==PRIMARY}
    history = read(BASE)[PRIMARY,'aware']
    path = root/'tiny-stories-1m'
    out.mkdir(mode=0o700)
    draws,cal,test = horizon.windows(path,out,seeds=SEEDS,split=32800,offset=32,
                                    exclude=(BASE/'horizon_windows.csv',BASE/'joint_windows.csv'))
    if (out/'horizon_windows.csv').read_bytes()!=(BASE/'frontier_windows.csv').read_bytes():
        raise ValueError('window mismatch')
    results = []
    for mode in MODES:
        # Load each model independently. Exclude model and tokenizer setup from timing.
        model,proj,bases,*_ = joint_inputs(path,path/'TinyStoriesV2-GPT4-valid.txt',SOURCE,1)
        work = out/mode
        work.mkdir(mode=0o700)
        horizon.CONTEXT = model,proj,bases,draws,torch.tensor(cal),torch.tensor(test),work
        gate = Gate(mode,menu,archive,work,history,records)
        start = perf_counter()
        actual = horizon.worker((PRIMARY,'aware'),audit=gate,solver=gate.solve_layer)
        elapsed = perf_counter()-start
        for row,old in zip(actual,history,strict=True):
            if row[2:14]!=tuple(old[k] for k in horizon.HEADER[2:14]):
                raise ValueError('training mismatch')
        if [x[0] for x in gate.timings]!=list(range(1,33)):
            raise ValueError('incomplete run')
        verify = sum(x[1] for x in gate.timings)/1000
        generation = sum(x[2] for x in gate.timings)/1000
        results.append((mode,len(gate.timings),elapsed,verify,generation,elapsed+generation,gate.prev))
    save(out,'menu_live.csv',['mode','rounds','training_with_gate_s','gate_s',
                              'offline_prove_s','serial_estimate_s','head'],results)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
