"""On-trajectory baselines, exact ranking, rank analysis and common-input shift."""
import json
import math
import subprocess
import tempfile
import recipient
import os
import sys
from pathlib import Path

import numpy as np
from search import HERE, metric, measure, probe, num, raw
from windows import extra

sys.path.insert(0,str(HERE.parent/"factor_mean"))
import baseline
import study as s

ROOT = s.U/"release_audit"
LAYERS = s.LAYERS
LIMIT = .002


def get_data():
    path = Path(os.environ["T"])/"tiny-stories-1m"
    model, proj, bases, *_ = s.joint_inputs(path, path/"TinyStoriesV2-GPT4-valid.txt",
                                           s.SOURCE, 1, ranks=dict.fromkeys(LAYERS, 8))
    cal, test, draws, manifest = s.windows(path)
    domains, other_cal, fresh, windows = extra(s, path)
    f = ROOT/"windows.json"
    if f.exists():
        assert json.loads(f.read_text()) == windows
    else:
        s.dump(f, windows)
    return model, proj, bases, cal, test, draws, manifest, domains, other_cal, fresh, num.sha(windows)


def layer_options(seed, old, k, client, state, target, t, x):
    n, j = old["n"], old["round"]
    total = sum(map(num.integer, client))
    g = metric(64, t, x)
    opts, ends, audit = probe(target, total, n, t, x, 8, (seed,j,k)==(33209,1,"v_proj"))
    arms = {name:a for name,(a,_) in opts.items()}
    for name,(_,z) in opts.items():
        assert z == old["results"][name]["layers"][k]
    for rank in range(8,13):
        if rank != 8:
            opts = num.candidates(target,total,n,(t,x),rank)
        if num.passes(opts["dual"][1]):
            arms["adaptive"] = opts["dual"][0]
            assert opts["dual"][1]==old["results"]["adaptive"]["layers"][k]
            break
    assert "adaptive" in arms
    arms.update(ends)
    arms["factor"] = baseline.score(client,len(state.a.rows),total,(t,x))[0]
    arms["previous"] = state
    arms["zero"] = num.adapter_from_json({"a":[0]*512,"b":[0]*512},rank=8)
    step = np.linalg.norm(target-s.product(state))
    norm = np.linalg.norm(target)
    observations, residuals = {}, {}
    for name, a in arms.items():
        z, kp, ka, den = measure(a,total,n,t,x)
        residuals[name] = s.product(a)-target
        def ratios(v):
            return [z["p"]/v,z["a"]/v] if v else [None,None]
        observations[name] = dict(**z, passed=num.passes(z), kp=kp, ka=ka, denominator=den,
                                  target_norm=float(norm), step_norm=float(step),
                                  over_target=ratios(norm),over_step=ratios(step))
    return arms, observations, audit, (g,residuals)


def shift(proj, layers):
    stats = {}
    for k,(g,residuals) in layers.items():
        a = proj[k].input.flatten(0,1).numpy()
        h = a.T @ a
        h *= 64/np.trace(h)
        eta, w = min((float(np.max(np.abs(np.linalg.eigvalsh(h-(1-w)*np.eye(64)-w*g)))), float(w))
                     for w in np.linspace(0,1,101))
        squared = {name:float(np.sum(e*(h@e))) for name,e in residuals.items()}
        stats[k] = dict(eta_upper=eta, w=w, bound=(1+eta)*LIMIT**2, squared=squared)
    return stats


def evaluate(model, proj, exact, weights, layers, ids):
    h = s.hidden(model,proj,exact,ids)
    stats = shift(proj,layers)
    ref = s.reference(model,h,ids)
    effects, cache = {}, {}
    for name, pair in weights.items():
        key = tuple(z.tobytes() for z in pair.values())
        if key not in cache:
            v = s.hidden(model,proj,pair,ids)
            cache[key] = s.effects(model,v-h,ref)
        kl,diff = cache[key]
        assert math.isfinite(kl) and kl >= -1e-12 and math.isfinite(diff)
        effects[name] = dict(kl=kl, delta=diff)
    return dict(exact_nll=ref[2], utility=effects, layers=stats)


def run(receiver, tmp):
    assert __debug__
    model, proj, bases, cal, test, draws, manifest, domains, _, _, split = get_data()
    for source in baseline.sources():
        seed = source["seed"]
        assert manifest==source["manifest"]
        baseline.resize(s,proj,dict.fromkeys(LAYERS,8))
        state = s.joint_initial(seed,proj)
        directory = ROOT/"controls"
        directory.mkdir(exist_ok=True)
        if all((directory/f"{seed}-{i}.json").is_file() for i in range(1,5)):
            for i in range(1,5):
                saved = json.loads((directory/f"{seed}-{i}.json").read_text())
                assert saved["body"]["pin"]==num.sha([seed,i,source["checksum"],split])
                assert saved["checksum"]==num.sha(saved["body"])
            continue
        for old in source["rows"]:
            j,n = old["round"], old["n"]
            path = ROOT/"controls"/f"{seed}-{j}.json"
            path.parent.mkdir(exist_ok=True)
            pin = num.sha([seed,j,source["checksum"],split])
            if path.exists():
                saved = json.loads(path.read_text())
                body = saved["body"]
                assert body["pin"]==pin and saved["checksum"]==num.sha(body)
            baseline.resize(s,proj,{k:len(a.a.rows) for k,a in state.items()})
            clients = s.joint_terminals(model,proj,bases,state,draws[seed],j,participants=s.IDS[:n])
            assert num.sha({k:list(map(num.factors,clients[k])) for k in LAYERS})==old["binding"]
            exact = {k:np.mean(list(map(s.product,clients[k])),axis=0) for k in LAYERS}
            s.hidden(model,proj,exact,cal)
            choices, obs, audit, layers = {}, {}, {}, {}
            for k in LAYERS:
                t,x = num.sketch(proj[k].input.flatten(0,1).numpy())
                assert num.sha([t,x.tolist()])==old["metrics"][k]
                choices[k],obs[k],audit[k],layers[k] = layer_options(
                    seed,old,k,clients[k],state[k],exact[k],t,x)
            weights = {name:{k:s.product(choices[k][name]) for k in LAYERS}
                       for name in choices[LAYERS[0]]}
            state = {k:choices[k]["adaptive"] for k in LAYERS}
            delivery_file = Path(tmp)/"adapter.bin"
            delivery_file.write_bytes(recipient.encode(seed,j,state))
            print(json.dumps([seed,j,str(delivery_file)]),file=receiver.stdin,flush=True)
            delivery = json.loads(receiver.stdout.readline())
            delivery_file.unlink()
            assert (delivery["seed"],delivery["round"])==(seed,j)
            if path.exists():
                assert delivery["head"]==body["delivery"]["head"]
                assert obs==body["layers"]
                continue
            scores = {name:evaluate(model,proj,exact,weights,layers,ids)
                      for name,ids in dict(original=test,**domains).items()}
            assert abs(scores["original"]["exact_nll"]-old["exact_nll"]) < 1e-12
            for arm,entry in old["results"].items():
                for key in ("kl","delta"):
                    assert abs(scores["original"]["utility"][arm][key]-entry[key]) < 1e-12
            for dm in scores.values():
                for k,z in dm["layers"].items():
                    for arm,q in z["squared"].items():
                        if obs[k][arm]["passed"]:
                            assert q<=z["bound"]+1e-14
            body = dict(pin=pin, seed=seed, round=j, layers=obs, search=audit, domains=scores, delivery=delivery)
            s.dump(path,dict(body=body,checksum=num.sha(body)))
            print("validated",seed,j,flush=True)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    with tempfile.TemporaryDirectory() as tmp:
        with subprocess.Popen([sys.executable, str(HERE/"recipient.py"), sys.argv[1]],
                              stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as r:
            try:
                run(r,tmp)
            finally:
                r.stdin.close()
            assert r.wait()==0
