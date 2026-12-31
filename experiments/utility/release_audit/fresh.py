"""Unscreened numerical replication. No new cryptographic proofs."""
import json
import sys
from pathlib import Path

import numpy as np
from controls import s, baseline, get_data, num, ROOT, LAYERS


def updates(model, proj, bases, state, draws, j, participants, steps):
    # One call is two consecutive Q16 steps per client. The longer cohort
    # continues from each client's own result, without an intermediate merge.
    windows = {c:draws[c][(j-1)*4:j*4] for c in participants}
    first = s.joint_terminals(model,proj,bases,state,windows,1,participants=participants)
    if steps==2:
        return first
    assert steps==4
    second = {k:[] for k in LAYERS}
    for idx,c in enumerate(participants):
        local = {k:first[k][idx] for k in LAYERS}
        out = s.joint_terminals(model,proj,bases,local,windows,2,participants=[c])
        for k in LAYERS:
            second[k].append(out[k][0])
    return second


def one(model, proj, bases, cal, draws, split, seed, steps):
    file = ROOT/"fresh"/f"{seed}-{steps}.json"
    file.parent.mkdir(exist_ok=True)
    rows = []
    if file.exists():
        data = json.loads(file.read_text())
        assert data["split"]==split and data["seed"]==seed and data["steps"]==steps
        rows = data["rows"]
        assert data["checksum"]==num.sha(rows)
        if len(rows)==4 or not rows[-1]["accepted"]:
            return
    baseline.resize(s,proj,dict.fromkeys(LAYERS,8))
    state = s.joint_initial(seed,proj)
    for j,n in enumerate(s.SCHEDULE,1):
        baseline.resize(s,proj,{k:len(y.a.rows) for k,y in state.items()})
        clients = updates(model,proj,bases,state,draws,j,s.IDS[:n],steps)
        exact = {k:np.mean(list(map(s.product,clients[k])),axis=0) for k in LAYERS}
        s.hidden(model,proj,exact,cal)
        result, pending = {}, {}
        for k in LAYERS:
            t,x = num.sketch(proj[k].input.flatten(0,1).numpy())
            total = sum(map(num.integer,clients[k]))
            layer = dict(metric=num.sha([t,x.tolist()]),tries=[])
            for r in range(8,13):
                opts = num.candidates(exact[k],total,n,(t,x),r,ranking="integer")
                if r==8:
                    layer["fixed"] = {name:z for name,(_,z) in opts.items()}
                a,z = opts["dual"]
                layer["tries"].append(z)
                if num.passes(z):
                    pending[k] = a
                    break
            result[k]=layer
        row = dict(round=j,n=n,layers=result,accepted=len(pending)==2,
                   binding=num.sha({k:list(map(num.factors,clients[k])) for k in LAYERS}))
        if j<=len(rows):
            assert rows[j-1]==row
        else:
            rows.append(row)
            s.dump(file,dict(seed=seed,steps=steps,split=split,rows=rows,checksum=num.sha(rows)))
        print(seed,steps,j,row["accepted"],[len(z["tries"]) for z in result.values()],flush=True)
        if not row["accepted"]:
            return
        state = pending


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    model, proj, bases, *_, calibration, fresh, split = get_data()
    for seed, draws in fresh.items():
        for steps in (2,4):
            one(model,proj,bases,calibration,draws,split,seed,steps)
