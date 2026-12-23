"""Bound missing reload costs optimistically. Also remove same-shape timing noise."""
import sys
from pathlib import Path
from statistics import median
from amortize import shape,runtime,audit,cross,admissions
from paired import CAP,ARMS,read
from report import save


def sensitivity(folder):
    rows=audit(folder)
    scenarios=[]
    cache=[]
    for p in CAP:
        d,b=[[r for r in rows if r['policy']==p and r['arm']==arm] for arm in ARMS]
        def startup(g):
            return sum(r['compile']+r['setup'] for r in {shape(r):r for r in g}.values())
        gap=startup(d)-startup(b)
        same=[runtime(y)-runtime(x) for x,y in zip(d,b,strict=True) if shape(x)==shape(y)]
        saving=sum(map(runtime,b))-sum(map(runtime,d))
        scenarios.append(dict(policy=p,same_shape_pairs=len(same),
            same_shape_saving_s=sum(same),adjusted_saving_s=saving-sum(same),
            adjusted_blocks=cross(gap,saving-sum(same))))
        samples={shape(r):[] for r in d}
        for r in rows:
            if r['cache']=='reload' and shape(r) in samples:
                samples[shape(r)].append(r['acquire_s'])
        probe=folder/'reload_probe.json'
        if probe.exists():
            obj=read(probe)
            s=tuple(obj['shape'])
            if s in samples and not samples[s]:
                assert len(obj['samples'])==3 and min(obj['samples'])>0
                samples[s]=obj['samples']
        optimistic={k:dict(reload_s=median(v) if v else 0) for k,v in samples.items()}
        unknown={k:dict(reload_s=int(not v)) for k,v in samples.items()}
        for size in range(2,len(samples)+1):
            # The padded arm needs exactly two circuits, both resident after one block.
            count,time=admissions(d,optimistic,size)
            _,missing=admissions(d,unknown,size)
            cache.append(dict(policy=p,capacity=size,reloads=count,unmeasured=int(missing),
                modeled_reload_s=time,net_saving_s=saving-time,
                max_mean_reload_s=max(0,saving/count) if count else None))
    save(folder/'same_shape.csv',scenarios)
    save(folder/'cache.csv',cache)


if __name__=='__main__':
    sensitivity(Path(sys.argv[1]))
