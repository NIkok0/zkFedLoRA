"""Post hoc diagnostic only. Never refit or change the locked routes."""
import csv
from plan import *

def check():
    locked=json.loads((R/'predictions.json').read_text())
    rows=[]
    for p in locked['plans']:
        if p['rounds']!=240 or p['counts'][0]!=144:
            continue
        w,n=p['width'],p['clients']
        rs=groups[w,n]
        d={c:load(w,n,c,'bench') for c in rs}
        for j in (0,1):
            def cost(m):
                s=sum(init(d[c]) for c in m)
                for r,k in zip(rs,p['counts']):
                    [t]=[x for x in d[route(m,r)]['trials'] if x['trial']==j and x['rank']==r]
                    s+=k*(t['prove']+t['verify'])
                return s
            best=choose(rs,cost)
            rows.append(dict(width=w,clients=n,trial=j,oracle='+'.join(map(str,best)),
                        **{s:100*(cost(m)/cost(best)-1) for s,m in p['choices'].items()}))
    assert len(rows)==12
    with (R/'sensitivity.csv').open('w') as f:
        out=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        out.writeheader()
        out.writerows(rows)
    for j in (0,1):
        print(j,{s:round(sum(r[s] for r in rows if r['trial']==j)/6,3) for s in p['choices']})
if __name__=='__main__': check()
