from models import *
import numpy as np

K=('out_proj','v_proj')
Q=65536
def rounded(y):return (y*Q+.5).floor()/Q
def encode(pair):
    return {k:(p.detach()*Q).long().flatten().tolist() for k,p in zip(('b','a'),pair)}
def mul(pair):return pair[0]@pair[1]

class Adapter(nn.Module):
    def __init__(self,linear):
        super().__init__()
        self.linear=linear
        self.delta=None
    def forward(self,x):
        self.input=x.detach()
        return self.linear(x)+x@self.delta

def load_base(name,d,stories):
    if name=='neo':
        from transformers import AutoModelForCausalLM,AutoTokenizer
        original=json.loads((U/'tinystories_alignment_long_horizon/environment.json').read_text())
        for file,k in [('pytorch_model.bin','checkpoint'),('tokenizer.json','tokenizer')]:
            assert sha((T/file).read_bytes())==original[k+'_sha256']
        tok=AutoTokenizer.from_pretrained(T,local_files_only=True)
        m=AutoModelForCausalLM.from_pretrained(T,local_files_only=True,use_safetensors=False)
        attention=m.transformer.h[-1].attn.attention
        def logits(b):return m(b[:,:-1],use_cache=False).logits
        seq=[tok.encode(s,add_special_tokens=False)[:9] for s in stories[:256]]
        assert min(map(len,seq))==9
        data=torch.tensor(seq)
        info=dict(params=sum(p.numel() for p in m.parameters()),weights=original['checkpoint_sha256'])
    else:
        info=json.loads((R/f'base{d}.json').read_text())
        m=Model(d)
        m.load_state_dict(torch.load(CACHE/f'base{d}.pt',weights_only=True)['model'])
        assert signature(m)==info['weights']
        attention=m.blocks[-1]
        def logits(b):return m(b[:,:-1])
        data=bytebatch(stories[:256])
    m.double().eval().requires_grad_(False)
    layers={k:Adapter(getattr(attention,k)) for k in K}
    for k,v in layers.items():setattr(attention,k,v)
    return logits,layers,data,info

def step(logits,layers,state,b):
    params={k:tuple(t.clone().detach().requires_grad_() for t in state[k]) for k in K}
    ps=[p for pair in params.values() for p in pair]
    for j in range(2):
        for k in K:layers[k].delta=mul(params[k])
        (loss(logits(b[j:j+1]),b[j:j+1])*(b.shape[1]-1)).backward()
        nn.utils.clip_grad_norm_(ps,.25,error_if_nonfinite=True)
        with torch.no_grad():
            for p in ps:
                p.copy_(rounded(p-.05*p.grad))
                p.grad=None
    return {k:tuple(p.detach() for p in pair) for k,pair in params.items()}

def sketch(a):
    x=a.flatten(0,1).numpy()
    d=x.shape[1]
    g=x.T@x
    vals,v=np.linalg.eigh(g*(d/np.trace(g)))
    tail=vals[:-8].mean()
    x=(v[:,-8:]*np.sqrt(np.maximum(vals[-8:]-tail,0))).T
    t=int(np.rint(tail*2**48))
    x=np.rint(x*2**24).astype(np.int64)
    assert 0<=t<2**49 and np.max(np.abs(x))<2**28
    return t,x

def project(target,t,x):
    d=len(target)
    g=np.eye(d)*(t/2**48)+(x/2**24).T@(x/2**24)
    g*=d/np.trace(g)
    lo,hi=0.,1.
    best=None
    for i in range(17):
        w=i if i<2 else (lo+hi)/2
        m=(1-w)*np.eye(d)+w*g
        v=np.linalg.svd(np.linalg.cholesky(m).T@target,full_matrices=False)[2][:2].T
        y=target@v
        e=y@v.T-target
        if i>=2:
            if (e*(g@e)).sum()>(e*e).sum():lo=w
            else:hi=w
        u,s,rot=np.linalg.svd(y,full_matrices=False)
        pair=tuple(rounded(torch.from_numpy(a)) for a in (u*np.sqrt(s),np.sqrt(s)[:,None]*rot@v.T))
        err=mul(pair).numpy()-target
        score=max((err**2).sum(),(err*(g@err)).sum())
        if best is None or score<best[0]:best=score,pair
    return best[1]

def check(target,pair,t,x):
    # Products of Q16 factors are exact binary fractions for this bounded run.
    d=len(target)
    e=(mul(pair).numpy()-target)*(2<<32)
    assert np.array_equal(e,np.rint(e)) and np.max(np.abs(e))<2**52
    e=e.astype(np.int64).astype(object)
    p=int((e*e).sum())
    z=x.astype(object)@e
    q=d*(t*p+int((z*z).sum()))
    trace=d*t+int((x.astype(object)**2).sum())
    den=(2<<32)**2
    return dict(param=(p/den)**.5,act=(q/(trace*den))**.5,ok=(250000*p<=den and 250000*q<=den*trace))

def trajectory(base,d,seed):
    logits,layers,data,info=base
    rng=torch.Generator().manual_seed(seed)
    state={k:(torch.zeros(d,2,dtype=torch.double),rounded(torch.randn(2,d,dtype=torch.double,generator=rng)*.05)) for k in K}
    test,cal=data[:16],data[64:80]
    for j in (1,2):
        offset=128+(seed-33401)*8+(j-1)*4
        clients=[step(logits,layers,state,data[i:i+2]) for i in (offset,offset+2)]
        exact={k:sum(mul(a[k]) for a in clients)/2 for k in K}
        with torch.no_grad():
            for k in K:layers[k].delta=exact[k]
            logits(cal)
            pending={};cases={};metrics={}
            for k in K:
                t,x=sketch(layers[k].input)
                target=exact[k].numpy()
                pair=project(target,t,x)
                metrics[k]=check(target,pair,t,x)
                metrics[k]["update_norm"]=float(torch.linalg.norm(exact[k]-mul(state[k])))
                metrics[k]["client_gap"]=float(torch.linalg.norm(mul(clients[0][k])-mul(clients[1][k])))
                pending[k]=pair
                cases[k]=dict(tail=t,x=x.ravel().tolist(),witness=dict(
                    clients=[encode(a[k]) for a in clients],candidate=encode(pair)))
            ref=logits(test)
            for k in K:layers[k].delta=mul(pending[k])
            alt=logits(test)
            utility=dict(nll=loss(alt,test).item(),exact_nll=loss(ref,test).item(),
                kl=(ref.softmax(-1)*(ref.log_softmax(-1)-alt.log_softmax(-1))).sum(-1).mean().item())
        yield j,metrics,cases,utility
        if not all(m['ok'] for m in metrics.values()):return
        state=pending
