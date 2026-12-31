"""Recreate each P3.3.4 training input and assess two controls once per projection."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from search import HERE, num
sys.path.insert(0,str(HERE.parent/"transfer"))
import models
import paired
import federate as ft

OUT = HERE.parents[1]/"results/utility/release_audit/transfer"
CACHE = Path(os.environ["CACHE334"]).resolve()
NAMES = ("previous","zero","accepted")


def product(d, pair):
    return (np.asarray(pair["b"],dtype=object).reshape(d,2) @
            np.asarray(pair["a"],dtype=object).reshape(2,d))


def run(name, d, seed, base):
    zero = np.zeros((d,d),dtype=object)
    state = dict.fromkeys(ft.K,zero)
    results = []
    for j, metrics, cases, utility in ft.trajectory(base,d,seed):
        record = paired.read(paired.R/f"{name}-{seed}-{j}.json")
        assert record["meta"] == dict(seed=seed,model=name,width=d,round=j,
            weights=base[3]["weights"],params=base[3]["params"],metrics=metrics,
            utility=utility,binding=paired.sha(cases))
        for k in ft.K:
            c = cases[k]
            witness = c["witness"]
            t,x = c["tail"],np.array(c["x"]).reshape(8,d)
            target = sum(product(d,p) for p in witness["clients"])
            accepted = product(d,witness["candidate"])
            norm = np.linalg.norm(target.astype(float))/(2*2**32)
            step = metrics[k]["update_norm"]
            for arm,y in zip(NAMES,(state[k],zero,accepted)):
                kp,ka,den = num.integer_scores(2*y-target,2,t,x)
                z = num._report(kp,ka,den)
                if arm=="previous":
                    assert abs(z["p"]-step)<1e-12
                if arm=="accepted":
                    assert num.passes(z) and (z["p"],z["a"])==(metrics[k]["param"],metrics[k]["act"])
                results.append(dict(model=name,width=d,seed=seed,round=j,layer=k,arm=arm,**z,
                       passed=num.passes(z),target_norm=float(norm),step_norm=step,kp=kp,ka=ka,denominator=den,
                       over_target=[float(z[v]/norm) if norm else None for v in ("p","a")],
                       over_step=[z[v]/step if step else None for v in ("p","a")]))
            state[k] = accepted
    assert len(results)==12
    return results


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    OUT.mkdir(exist_ok=True,parents=True)
    stories = models.corpus()
    # Freshly trained weights and temporary reports stay in the cache.
    models.R = CACHE
    models.torch.use_deterministic_algorithms(True)
    for d,names in paired.MODELS.items():
        for name in names:
            if name!="neo":
                models.torch.set_num_threads(2)
                models.train(d,stories)
                saved = json.loads((paired.R/f"base{d}.json").read_text())
                assert json.loads((CACHE/f"base{d}.json").read_text())==saved
            models.torch.set_num_threads(1)
            base = ft.load_base(name,d,stories)
            for seed in paired.SEEDS:
                f = OUT/f"{name}-{seed}.json"
                if f.exists():
                    assert len(paired.read(f))==12
                    continue
                paired.save(f,run(name,d,seed,base))
                print("validated", name, seed, flush=True)
            del base
