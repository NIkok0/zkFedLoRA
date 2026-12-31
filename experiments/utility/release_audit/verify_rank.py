"""Independent integer check of the proposed real-rank exclusion.

Regenerate the first round from public model assets. No checkpoint contains
client tensors. Descartes sign variations bound the count of roots above a cap.
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from sympy import Matrix

from controls import ROOT, LAYERS, s, num


def shifted_variations(coeffs, cap):
    # Horner composition p(x+cap), highest power first.
    poly = [1]
    for c in coeffs[1:]:
        poly = [a+cap*b for a,b in zip(poly+[c],[0]+poly)]
    signs = [a>0 for a in poly if a]
    return sum(a!=b for a,b in zip(signs,signs[1:]))


def verify():
    seed,k = 33209,"v_proj"
    source = json.loads((s.OUT/f"{seed}.json").read_text())
    assert num.sha(source["rows"])==source["checksum"]
    path = Path(os.environ["T"])/"tiny-stories-1m"
    model,proj,bases,*_ = s.joint_inputs(path,path/"TinyStoriesV2-GPT4-valid.txt",
                                        s.SOURCE,1,ranks=dict.fromkeys(LAYERS,8))
    cal,_,draws,manifest = s.windows(path)
    old = source["rows"][0]
    assert manifest==source["manifest"] and old["n"]==4
    clients = s.joint_terminals(model,proj,bases,s.joint_initial(seed,proj),draws[seed],1,participants=s.IDS[:4])
    assert num.sha({layer:list(map(num.factors,clients[layer])) for layer in LAYERS})==old["binding"]
    exact = {layer:np.mean(list(map(s.product,clients[layer])),axis=0) for layer in LAYERS}
    s.hidden(model,proj,exact,cal)
    t,x = num.sketch(proj[k].input.flatten(0,1).numpy())
    assert num.sha([t,x.tolist()])==old["metrics"][k]
    row = json.loads((ROOT/"controls/33209-1.json").read_text())
    assert num.sha(row["body"])==row["checksum"]
    cert = row["body"]["search"][k]["certificate"]
    u,v = cert["weight"]
    assert 0<=u<=v and v>0 and cert["rank"]==8
    # Independently materialize the two full 64x64 exact forms.
    x = Matrix(x.tolist())
    target = sum((Matrix(a.b.rows)*Matrix(a.a.rows) for a in clients[k]), Matrix.zeros(64))
    xtx = x.T*x
    trace = 64*t+xtx.trace()
    form = (v-u)*trace*Matrix.eye(64)+64*u*(xtx+t*Matrix.eye(64))
    gram = target.T*form*target
    den = int(v*trace*(4*2**32)**2)
    assert den==cert["denominator"] and int(gram.trace())==cert["trace"]
    assert hashlib.sha256(str(gram.tolist()).encode()).hexdigest()==cert["matrix_sha256"]
    coeffs = list(map(int,gram.charpoly().all_coeffs()))
    checks = cert["upper_checks"]
    assert len(checks)==8
    counts = [shifted_variations(coeffs,ch["upper"]) for ch in checks]
    assert all(q==ch["above"]<=i for i,(q,ch) in enumerate(zip(counts,checks)))
    lower = int(gram.trace())-sum(ch["upper"] for ch in checks)
    assert lower==cert["tail_lower_numerator"] and lower*250000-den==cert["margin_integer"]
    assert (lower*250000>den)==cert["excludes_rank"]
    data = dict(seed=seed,round=1,layer=k,binding=old["binding"],metric=old["metrics"][k],
                certificate=cert,sign_variations=counts,checked=True)
    s.dump(ROOT/"rank_recheck.json",data)
    print("independent rank check",counts,lower/den,cert["excludes_rank"])


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    verify()
