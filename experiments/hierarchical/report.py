"""Check saved numerical evidence and tabulate full R1CS costs."""
import csv
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean,median

ROOT = Path(__file__).resolve().parent
SIZES = (8,16,32,64)
LAYERS = ('v_proj','out_proj')


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def read(name):
    with (ROOT/name).open() as f:
        return list(csv.DictReader(f))


def save(name,rows):
    with (ROOT/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def parse(count_file,tree_file):
    counts=[]
    for line in Path(count_file).read_text().splitlines():
        if not line.startswith('AGGREGATION CONSTRAINTS'):
            continue
        data=dict(re.findall(r'(\w+)=([^ ]+)',line))
        r,n,out=map(int,(data['rank'],data['clients'],data.get('output_rank',data['rank'])))
        mode='low-rank' if n*r+out<64 else 'dense'
        check(data['selected']==f'agg-v1-64x64-r{r}-o{out}-c{n}-{mode}',line)
        counts.append(dict(rank=r,out=out,n=n,mode=mode,constraints=int(data['count'])))
    lines=Path(tree_file).read_text().splitlines()
    check('PASS' in lines and not any('FAIL' in x for x in lines),'tree verification')
    nodes=[dict(zip(['layer','node','constraints','bytes','radius','candidate_hash'],x.split(',')[1:],strict=True))
           for x in lines if x.startswith('NODE,')]
    check(len(counts)==18 and len(nodes)==18,'missing measurements')
    save('counts.csv',counts)
    save('nodes.csv',nodes)


def costs():
    c={(int(x['rank']),int(x['out']),int(x['n'])):int(x['constraints']) for x in read('counts.csv')}
    check(len(c)==18,'missing shape')
    for n in SIZES:
        for g in (2,4,8,16):
            if g*2>n:
                continue
            for mid,out in ((4,4),(4,5),(5,5)):
                flat = c[4,out,n]
                local,top = c[4,mid,g],c[mid,out,n//g]
                total = local*(n//g)+top
                yield dict(n=n,group=g,mid=mid,out=out,flat=flat,local=local,top=top,
                           largest=max(local,top),total=total,proofs=n//g+1,
                           largest_reduction_pct=round(100*(1-max(local,top)/flat),3),
                           total_change_pct=round(100*(total/flat-1),3))


def verify_row(row,n,g):
    local = list(map(int,row['local_sse'].split('|')))
    check(len(local)==n//g,'group count')
    errors=local+[int(row['top_sse'])]
    budget=(n*65536**2)**2//500**2
    upper=sum(math.isqrt(x)+int(math.isqrt(x)**2!=x) for x in errors)**2
    exact=int(row['exact_sse'])
    check(int(row['threshold'])==budget and int(row['bound_sse'])==upper and 0<=exact<=upper,'bound')
    check([int(row[x]) for x in ('feasible','certified','false_reject')]==
          [exact<=budget,upper<=budget,exact<=budget<upper],'decision')


def summary():
    groups=defaultdict(list)
    seen=set()
    for row in read('archive.csv'):
        i,partner,r,mid=map(int,[row[k] for k in ('round','partner','rank','mid')])
        verify_row(row,4,2)
        policy={r:'input',r+1:'plus1',2*r:'double'}[mid]
        label=row['kind']
        if label=='fixed':
            check(row['exact_sse']==row['flat_sse'],'fixed candidate changed')
        groups['archive',label,policy].append(row)
        seen.add((i,row['layer'],partner,policy,label))
    check(seen=={(i,l,p,m,k) for i in range(1,9) for l in LAYERS for p in (1,2,3)
                 for m in ('input','plus1','double') for k in ('fixed','recomputed')},'archive coverage')
    seen.clear()
    for row in read('cohorts.csv'):
        seed,n,g,mid=map(int,[row[k] for k in ('seed','n','group','mid')])
        verify_row(row,n,g)
        check(int(row['flat_pass'])==(int(row['flat_sse'])<=int(row['threshold'])),'flat pass')
        groups['cohort','recomputed',str(mid)].append(row)
        seen.add((seed,row['layer'],n,g,mid))
    check(seen=={(seed,l,n,g,m) for seed in range(27500,27506) for l in LAYERS
                 for n in SIZES for g in (2,4,8,16) if 2*g<=n for m in (4,5,8)},'cohort coverage')
    for (source,kind,policy),rows in groups.items():
        check(len(rows)==(48 if source=='archive' else 156),'duplicates')
        yield dict(source=source,kind=kind,intermediate=policy,cases=len(rows),
                   flat_pass=sum(int(x['flat_sse'])<=int(x['threshold']) for x in rows),
                   feasible=sum(int(x['feasible']) for x in rows),
                   certified=sum(int(x['certified']) for x in rows),
                   false_reject=sum(int(x['false_reject']) for x in rows),
                   median_sse_ratio=round(median(int(x['exact_sse'])/int(x['flat_sse']) for x in rows),5))


def sample_errors(x):
    return list(map(int,x['local_sse'].split('|')))+[int(x['top_sse'])]


def allocate(errors,tau,bins):
    if bins==0:
        return [60000000]*len(errors)
    unit=math.isqrt(tau)//bins
    return [(math.isqrt(e-1)//unit+1)*unit if e else 0 for e in errors]


def budgets():
    rows=[x for x in read('cohorts.csv') if x['n']=='64' and x['group']=='8']
    for mid in (4,5,8):
        cases=[x for x in rows if int(x['mid'])==mid]
        for bins in (0,16,32,64,128):
            accepted=0
            for x in cases:
                errors=sample_errors(x)
                tau=int(x['threshold'])
                radii=allocate(errors,tau,bins)
                accepted+=sum(radii)**2<=tau and all(e<=r*r for e,r in zip(errors,radii))
            yield dict(mid=mid,policy='fixed60M' if not bins else f'grid{bins}',cases=len(cases),accepted=accepted)


def pilot():
    for layer in LAYERS:
        nodes=[x for x in read('nodes.csv') if x['layer']==layer]
        check([int(x['node']) for x in nodes]==list(range(9)),'node order')
        sample,=[x for x in read('cohorts.csv') if (x['seed'],x['layer'],x['n'],x['group'],x['mid'])==
                 ('27500',layer,'64','8','4')]
        errors=sample_errors(sample)
        radii=allocate(errors,int(sample['threshold']),64 if layer=='v_proj' else 0)
        for i,(node,e,r) in enumerate(zip(nodes,errors,radii,strict=True)):
            check(int(node['radius'])==r and e<=r*r,'node bound')
            expected=385636 if layer=='v_proj' and i==8 else 373227
            check(int(node['constraints'])==expected and node['bytes']=='164','node shape')
        check(sum(radii)**2<=int(sample['threshold']),'budget')


if __name__=='__main__':
    if len(sys.argv)>1:
        parse(*sys.argv[1:])
    pilot()
    save('budgets.csv',list(budgets()))
    save('costs.csv',list(costs()))
    save('summary.csv',list(summary()))
    print((ROOT/'summary.csv').read_text())
    q=read('quality.csv')
    check(len(q)==56,'quality coverage')
    for mode in ('mid-input','mid4','mid5'):
        delta=[float(x['delta']) for x in q if x['mode']==mode]
        print(mode,len(delta),mean(delta),min(delta),max(delta))
