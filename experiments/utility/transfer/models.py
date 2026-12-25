from pathlib import Path
import torch,sys,json,hashlib,os,random
from torch import nn
import torch.nn.functional as F
U=Path(__file__).resolve().parents[2]/'results'
R=U/'utility/transfer'
R.mkdir(exist_ok=True,parents=True)
T=Path(os.environ['T'])/'tiny-stories-1m'
CACHE=Path(os.environ['CACHE334']).resolve()
CACHE.mkdir(exist_ok=True,parents=True)

def sha(data):return hashlib.sha256(data).hexdigest()
def dump(f,d):
    tmp=f.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,allow_nan=False,sort_keys=True)+'\n')
    tmp.replace(f)

def corpus():
    raw=(T/'TinyStoriesV2-GPT4-valid.txt').read_bytes()
    meta=json.loads((U/'tinystories_alignment_long_horizon/environment.json').read_text())
    assert sha(raw)==meta['dataset_sha256']
    stories=list(dict.fromkeys(s.strip() for s in raw.decode().split('<|endoftext|>') if len(s.strip())>=160))
    random.Random(33400).shuffle(stories)
    assert len(stories)>2400
    return stories
def bytebatch(stories):
    return torch.tensor([list(s.encode()[32:65]) for s in stories],dtype=torch.long)
def loss(logits,b):
    return F.cross_entropy(logits.flatten(0,1),b[:,1:].flatten())

class Block(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.norm=nn.LayerNorm(d)
        self.qk=nn.Linear(d,2*d,bias=False)
        self.v_proj=nn.Linear(d,d,bias=False)
        self.out_proj=nn.Linear(d,d,bias=False)
        self.ff=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,4*d),nn.GELU(),nn.Linear(4*d,d))
    def forward(self,x):
        a=self.norm(x)
        q,k=self.qk(a).chunk(2,dim=-1)
        v=self.v_proj(a)
        def heads(t):return t.reshape(*t.shape[:2],-1,32).transpose(1,2)
        y=F.scaled_dot_product_attention(heads(q),heads(k),heads(v),is_causal=True)
        x=x+self.out_proj(y.transpose(1,2).reshape_as(x))
        return x+self.ff(x)

class Model(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.tokens=nn.Embedding(256,d)
        self.pos=nn.Parameter(torch.zeros(1,32,d))
        self.blocks=nn.Sequential(*[Block(d) for _ in range(16)])
        self.head=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,256,bias=False))
    def forward(self,x):
        return self.head(self.blocks(self.tokens(x)+self.pos[:,:x.size(1)]))

def signature(m):
    h=hashlib.sha256()
    for t in m.state_dict().values():h.update(t.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def train(d,stories):
    torch.manual_seed(33400)
    m=Model(d)
    optimizer=torch.optim.AdamW(m.parameters(),lr=.0004,weight_decay=.01)
    batches=bytebatch(stories[256:256+2048]).view(256,8,33)
    test=bytebatch(stories[:64])
    snapshot=CACHE/f'base{d}.pt'
    @torch.no_grad()
    def evaluate():return loss(m(test[:,:-1]),test).item()
    info=dict(d=d,params=sum(p.numel() for p in m.parameters()),seed=33400,
              data=sha(batches.numpy().tobytes()),initial=evaluate(),trace=[])
    start=0
    if snapshot.exists():
        a=torch.load(snapshot,weights_only=True)
        assert a['info']['data']==info['data']
        info=a['info'];start=a['step']
        m.load_state_dict(a['model']);optimizer.load_state_dict(a['opt'])
    for j in range(start,256):
        b=batches[j]
        optimizer.zero_grad(set_to_none=True)
        z=loss(m(b[:,:-1]),b)
        z.backward()
        nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        if (j+1)%32==0:
            info['trace'].append([j+1,z.item()])
            tmp=snapshot.with_suffix('.tmp')
            torch.save(dict(info=info,step=j+1,model=m.state_dict(),opt=optimizer.state_dict()),tmp)
            tmp.replace(snapshot)
            print(d,j+1,z.item(),flush=True)
    info.update(final=evaluate(),weights=signature(m))
    dump(R/f'base{d}.json',info)
    print(info,flush=True)

if __name__=='__main__':
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    data=corpus()
    for d in [64,128,256]:train(d,data)
