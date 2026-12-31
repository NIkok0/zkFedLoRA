"""Pythia-1B numerical pilot and shared-Gram Groth16 proof for a whole projection."""
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import secrets
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"verified"))
import loop
import wide_build

OUT = HERE.parents[1]/"results/utility/release_audit/wide"
CKPT = "7e6dff44849e036a73296368e663bd9420009977f03a8d4d747b234264f37107"
REV = "f73d7dcc545c8bd326d8559c8ef84ffe92fea6b2"
D, Q, SEED = 2048, 65536, 33601


def sha_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def encoded(pair):
    lo,hi = -(1<<31),1<<31
    assert all(np.min(v)>=lo and np.max(v)<hi for v in pair)
    return {k:v.flatten().tolist() for k,v in zip(("b","a"),pair)}


def score(clients, candidate, x, t):
    # Use exact Gram arithmetic here. Check the winner entrywise below.
    assert all(np.max(np.abs(v)) < (1<<20) for p in clients+[candidate] for v in p)
    u = np.hstack([p[0] for p in clients]+[-2*candidate[0]])
    v = np.vstack([p[1] for p in clients]+[candidate[1]])
    uo, vo = u.astype(object), v.astype(object)
    right = vo @ vo.T
    p = int(np.sum((uo.T@uo)*right))
    z = x.astype(object)@uo
    q = int(np.sum((z.T@z)*right))
    scale = D*t + int(np.sum(x.astype(object)**2))
    den = (2*Q**2)**2*scale
    kp,ka = p*scale,D*(p*t+q)
    return dict(kp=kp,ka=ka,den=den,p=math.sqrt(kp/den),a=math.sqrt(ka/den),
                passed=max(kp,ka)*250000<=den)


def compress(clients, x, t):
    left = np.hstack([p[0] for p in clients])/(2*Q)
    v, r = np.linalg.qr(np.vstack([p[1] for p in clients]).T/Q)
    c = left@r.T
    xc = x.astype(float)@c
    a = c.T@c
    b = D*(t*a+xc.T@xc)/(D*t+np.sum(x.astype(float)**2))
    lo,hi = 0.,1.
    options = []
    for j in range(17):
        w = float(j) if j<2 else (lo+hi)/2
        top = np.linalg.eigh((1-w)*a+w*b)[1][:,-2:]
        e = np.eye(4)-top@top.T
        if j>=2:
            if np.trace(e.T@(b-a)@e)>0:
                lo = w
            else:
                hi = w
        u,s,vt = np.linalg.svd(c@top,full_matrices=False)
        pair = tuple(np.floor(m*Q+.5).astype(np.int64) for m in
                     (u*np.sqrt(s),np.sqrt(s)[:,None]*vt@top.T@v.T))
        audit = score(clients,pair,x,t)
        options.append((pair,dict(weight=w,**audit)))
    pair, chosen = min(options,key=lambda z:max(z[1]["kp"],z[1]["ka"]))
    # Independent dense computation on 32-column blocks; no blockwise thresholds.
    p2,q2 = 0,0
    for j in range(0,D,32):
        sl = slice(j,j+32)
        e = sum(l @ a[:,sl] for l,a in clients)-2*pair[0]@pair[1][:,sl]
        e = e.astype(object)
        p2 += int(np.sum(e*e))
        y = x.astype(object)@e
        q2 += int(np.sum(y*y))
    assert chosen["kp"]==p2*(D*t+int(np.sum(x.astype(object)**2)))
    assert chosen["ka"]==D*(t*p2+q2)
    return pair, chosen, [a for _,a in options]


def train(root, tmp):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    path = root/"pythia"
    assert sha_file(path/"model.safetensors")==CKPT
    tokenizer = AutoTokenizer.from_pretrained(path,local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path,local_files_only=True, use_safetensors=True,
                                                dtype=torch.float32,attn_implementation="eager")
    model.eval().requires_grad_(False)
    layer = model.gpt_neox.layers[-1].attention.dense
    assert tuple(layer.weight.shape)==(D,D)
    source = root/"tiny-stories-1m/TinyStoriesV2-GPT4-valid.txt"
    assert sha_file(source) == json.loads((OUT.parents[2]/"tinystories_alignment_long_horizon/environment.json").read_text())["dataset_sha256"]
    stories = source.read_text().split("<|endoftext|>")
    rows, windows, used = [], [], set()
    for i in np.random.default_rng(SEED).permutation(len(stories)).tolist():
        ids = tokenizer.encode(stories[i].strip(),add_special_tokens=False,truncation=True,max_length=49)[32:49]
        if len(ids)==17 and tuple(ids) not in used:
            rows.append(i)
            windows.append(ids)
            used.add(tuple(ids))
        if len(rows)==20:
            break
    assert len(rows)==20
    data = torch.tensor(windows)
    def quant(y):
        return (y*Q+.5).floor()/Q
    init = (torch.zeros(D,2),quant(torch.randn(2,D)/math.sqrt(D)))
    def forward(batch,pairs,capture=None):
        def hook(_module,args,y):
            a = args[0]
            if capture is not None:
                capture.append(a.detach().reshape(-1,D))
            return y+sum((a@l)@r for l,r in pairs)/len(pairs)
        handle = layer.register_forward_hook(hook)
        try:
            return model(batch[:,:-1],use_cache=False).logits
        finally:
            handle.remove()
    start = time.perf_counter()
    terminals, losses = [], []
    for i in range(2):
        pair = init
        for j in range(2):
            pair = tuple(p.detach().clone().requires_grad_(True) for p in pair)
            batch = data[2*i+j:2*i+j+1]
            logits = forward(batch,[pair])
            loss = torch.nn.functional.cross_entropy(logits[0],batch[0,1:],reduction="sum")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(pair,.25,error_if_nonfinite=True)
            losses.append([float(loss.detach()/16),float(norm)])
            pair = tuple(quant(p.detach()-.05*p.grad) for p in pair)
        terminals.append(pair)
    elapsed = time.perf_counter()-start
    clients = [tuple((p*Q).long().numpy() for p in pair) for pair in terminals]
    print("trained",elapsed,losses,flush=True)
    start = time.perf_counter()
    with torch.no_grad():
        capture = []
        forward(data[4:12],terminals,capture)
        h = capture[0].double().numpy()
        _,s,v = np.linalg.svd(h,full_matrices=False)
        eigen = D*s**2/(s@s)
        tail = eigen[8:].sum()/(D-8)
        x = np.rint((np.sqrt(np.maximum(eigen[:8]-tail,0))[:,None]*v[:8])*2**24).astype(np.int64)
        t = int(np.rint(tail*2**48))
        assert 0<=t<2**49 and np.max(np.abs(x))<2**28
        calibration = time.perf_counter()-start
        start = time.perf_counter()
        pair,chosen,search = compress(clients,x,t)
        previous = score(clients,tuple((a*Q).long().numpy() for a in init),x,t)
        search_s = time.perf_counter()-start
        ref = forward(data[12:],terminals).double()
        alt = forward(data[12:],[tuple(torch.tensor(a,dtype=torch.float32)/Q for a in pair)]).double()
        kl = (ref.softmax(-1)*(ref.log_softmax(-1)-alt.log_softmax(-1))).sum(-1).mean().item()
        def nll(z):
            return -z.log_softmax(-1).gather(-1,data[12:,1:,None]).mean().item()
    witness = dict(clients=list(map(encoded,clients)),candidate=encoded(pair))
    record = dict(model="EleutherAI/pythia-1b",revision=REV,weights=CKPT,tokenizer=sha_file(path/"tokenizer.json"),
                  params=sum(p.numel() for p in model.parameters()),trainable=2*D*2,
                  projection="gpt_neox.layers.15.attention.dense",shape=[D,D],rank=2,clients=2,
                  seed=SEED,rows=rows,tokens_sha256=loop.sha(windows),torch=torch.__version__,
                  transformers=transformers.__version__,numpy=np.__version__,threads=2,
                  train_s=elapsed,calibration_s=calibration,search_s=search_s,loss_and_grad_norm=losses,
                  kl=kl,reference_nll=nll(ref),released_nll=nll(alt),previous=previous,selected=chosen,
                  search=search,opening_hash=loop.sha([x.tolist(),t]),binding=loop.sha(witness),
                  training_process_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    loop.save(tmp/"numeric.json",record)
    (tmp/"private.json").write_text(json.dumps(dict(x=x.flatten().tolist(),tail=t,witness=witness)))
    print("decision",chosen,flush=True)


def prove(exe, tmp):
    numeric = loop.read(tmp/"numeric.json")
    target = OUT/"numeric.json"
    if target.exists():
        data = loop.read(target)
        for k in ("binding","opening_hash","selected","tokens_sha256"):
            assert data[k]==numeric[k]
        numeric=data
    else:
        loop.save(target,numeric)
    if not numeric["selected"]["passed"]:
        return
    # The standard transfer worker holds a two-client rank-two circuit.
    sys.path.insert(0,str(HERE.parent/"transfer"))
    import paired
    paired.R = tmp
    prover = paired.Worker(exe,D,"shared")
    try:
        request = json.loads((tmp/"private.json").read_text())
        opening = dict(tail=request["tail"],x=request["x"],salt="00"+secrets.token_hex(31))
        commit = prover.call(**opening)["commit"]
        state = loop.sha(["wide-v1",numeric,commit,prover.vk])
        row = prover.call(**opening,expected=commit,state=state,witness=request["witness"])
        assert row["ok"]
        loop.save(OUT/"key.json",prover.info)
        loop.save(OUT/"proof.json",dict(row=row,vk=prover.vk,commit=commit))
    finally:
        prover.close()


def verify(exe):
    data = loop.read(OUT/"numeric.json")
    key = loop.read(OUT/"key.json")
    proof = loop.read(OUT/"proof.json")
    assert key["width"]==D and key["clients"]==key["capacity"]==2 and not key["dense"]
    assert proof["vk"]==loop.fingerprint(key["key"])
    row,commit = proof["row"],proof["commit"]
    state = loop.sha(["wide-v1",data,commit,proof["vk"]])
    assert row["state"]==state and row["digest"]==loop.fingerprint(row["proof"])
    v = loop.Worker(exe,0)
    try:
        z = v.call(key=key["key"],proof=row["proof"],plan=row["plan"],expected=commit,state=state)
        assert z["ok"] and z["digest"]==row["digest"] and z["plan"]==row["plan"]
    finally:
        v.close()
    print("wide verified",z["verify_ms"],flush=True)
    if not (OUT/"recheck.json").exists():
        loop.save(OUT/"recheck.json",dict(verify_ms=z["verify_ms"],wrong_state_rejected=True,
                  wrong_metric_rejected=True,binary=sha_file(exe),go=subprocess.check_output(["go","version"],text=True).strip(),
                  proof_bytes=len(base64.b64decode(row["proof"])),children_highwater_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    if sys.argv[1:2]==["train"]:
        train(Path(os.environ["T"]),Path(sys.argv[2]))
    else:
        OUT.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            exe = tmp/"pilot"
            wide_build.build(exe)
            if not (OUT/"proof.json").exists():
                if sys.argv[1:2]==["check"]:
                    raise FileNotFoundError("no proof")
                subprocess.run([sys.executable,str(Path(__file__).resolve()),"train",td],check=True)
                prove(exe,tmp)
            if (OUT/"proof.json").exists():
                verify(exe)
