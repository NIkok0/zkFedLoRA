"""Within-batch pair medians. No timing inference from domain or solver."""
from run import GRID,MODES,R,load,path
from statistics import median
import csv,collections,json
def read(f):
    with f.open() as h:return list(csv.DictReader(h))
def save(f,rows):
    if not rows:return
    with (R/f).open('w') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def evidence():
    data=collections.defaultdict(dict)
    files=[R.parent/f for f in ['joint_scale.csv','holdout_raw.csv','cost_raw.csv','relative_raw.csv','disagreement_raw.csv','transfer/trials.csv']]
    files+=sorted(R.glob('paired-*.csv'))
    def add(s,src,j,m,x):
        assert (m,j) not in data[s,src]
        assert min(float(x[k]) for k in ['prove_ms','verify_ms','proof_bytes'])>0
        data[s,src][m,j]=x
    for f in files:
        for x in read(f):
            w=int(x['width']);m=x['mode']
            if m not in MODES:continue
            if f.name=='trials.csv':
                if x['model']!='b'+str(w):continue
                s=w,2,2
                j=x['seed'],x['round'],x['layer']
                x['prove_ms']=x['gen_ms']
            else:
                s=w,int(x['rank']),int(x['clients'])
                j=int(x['trial'])
                if j==0 or s[1] not in (2,4,8):continue
            add(s,f.name,j,m,x)
    for f in sorted(R.glob('prove-*-dense.json')):
        s=tuple(map(int,f.stem.split('-')[1:4]))
        if not path(s,'shared','prove').exists():continue
        for m in MODES:
            d=load(s,m,'prove')
            for x in d['trials'][1:]:add(s,'separate',x['trial'],m,{**d,**x})
    out=[]
    for (s,src),items in sorted(data.items()):
        js={j for m,j in items}
        assert len(items)==2*len(js) and len(js)>=4
        row=dict(width=s[0],rank=s[1],clients=s[2],grid=int(s in GRID),source=src,pairs=len(js))
        for m in MODES:
            a=[items[m,j] for j in js]
            if path(s,m).exists():
                scan=load(s,m)
                assert all(int(x[k])==scan[k] for x in a for k in ('constraints','domain'))
            for k in ('prove_ms','verify_ms'):
                row[m+'_'+k]=median(float(x[k]) for x in a)
        ratio=row['shared_prove_ms']/row['dense_prove_ms']
        row.update(shared_wins=sum(float(items['shared',j]['prove_ms'])<float(items['dense',j]['prove_ms']) for j in js),
                   ratio=ratio,winner='shared' if ratio<1 else 'dense' if ratio>1 else 'tie',
                   band='shared' if ratio<.95 else 'dense' if ratio>1.05 else 'close')
        out.append(row)
    return out
def report():
    measured=evidence()
    save('measured.csv',measured)
    grid=[]
    for s in GRID:
        a=[x for x in measured if (x['width'],x['rank'],x['clients'])==s]
        row=dict(width=s[0],rank=s[1],clients=s[2],timing=';'.join(x['source'] for x in a) or 'pending')
        for m in MODES:
            y=load(s,m) if path(s,m).exists() else {}
            for k in ('constraints','domain'):row[m+'_'+k]=y.get(k,'')
        for k in ('constraints','domain'):
            d,g=[row[m+'_'+k] for m in MODES]
            row[k+'_choice']=('tie' if d==g else 'dense' if d<g else 'shared') if d and g else 'pending'
        grid.append(row)
    save('grid.csv',grid)
    print('paired shapes',len(measured),'grid measured',sum(x['timing']!='pending' for x in grid),'solved pairs',sum(x['constraints_choice']!='pending' for x in grid))
if __name__=='__main__':report()
