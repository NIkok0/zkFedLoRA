"""Post hoc lower bound, never used to choose or evaluate locked routes."""
from collections import defaultdict
from experiment import R
import csv

def main():
    pairs=defaultdict(list)
    with (R/'replay.csv').open() as f:
        for a in csv.DictReader(f):
            start=a['load'].split('-')[0]
            if a['split']=='test' and int(a['h'])>=60 and start!='middle':
                pairs[a['w'],a['n'],a['scenario'],a['h'],start].append(a)
    assert len(pairs)==48
    out=[]
    for (w,n,session,h,start),rows in pairs.items():
        assert len(rows)==2 and len(set(r['load'] for r in rows))==2
        assert rows[0]['robust_menu']==rows[1]['robust_menu']
        regret=[]
        for r in rows:
            t=[float(r[f'menu{i}_s']) for i in range(3)]
            regret.append([100*(v/min(t)-1) for v in t])
        worst=[max(p) for p in zip(*regret)]
        m=int(rows[0]['robust_menu'])
        out.append(dict(w=w,n=n,session=session,h=h,start=start,lower_pct=min(worst),
            hindsight_menu=worst.index(min(worst)),locked_menu=m,locked_pct=worst[m],
            gap_pp=worst[m]-min(worst)))
    with (R/'diagnostic.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=out[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(out)
if __name__=='__main__':main()
