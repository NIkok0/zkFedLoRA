"""Read locked predictions, then replay independently measured online samples."""
from plan import *
import csv
from statistics import mean

def report():
    locked=json.loads((R/'predictions.json').read_text())
    assert locked==predict()
    rows=[]
    for p in locked['plans']:
        w,n,h,counts=[p[k] for k in ('width','clients','rounds','counts')]
        rs=groups[w,n]
        measurements={c:load(w,n,c,'bench') for c in rs}
        def breakdown(m):
            return (sum(init(measurements[c]) for c in m),
                    sum(k*online(measurements[route(m,r)],r) for k,r in zip(counts,rs)))
        def cost(m):
            return sum(breakdown(m))
        best=choose(rs,cost)
        for name,m in p['choices'].items():
            cold,warm=breakdown(m)
            pred=p['predicted_s'][menus(rs).index(m)]
            rows.append(dict(width=w,clients=n,rounds=h,mix='low' if counts[0]>counts[-1] else 'high',
                strategy=name,capacities='+'.join(map(str,m)),oracle='+'.join(map(str,best)),
                startup_s=cold,online_s=warm,total_s=cold+warm,oracle_s=cost(best),predicted_s=pred,
                regret_pct=100*(cost(m)/cost(best)-1),hit=int(m==best)))
    assert len(rows)==192
    with (R/'replay.csv').open('w') as f:
        out=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        out.writeheader()
        out.writerows(rows)
    for mix in ['low','high']:
        for h in [10,60,240,960]:
            print(mix,h)
            for s in ('rank','constraints','fft','lifecycle'):
                a=[r for r in rows if r['mix']==mix and r['rounds']==h and r['strategy']==s]
                assert len(a)==6
                v=[r['regret_pct'] for r in a]
                print(s,sum(r['hit'] for r in a),round(mean(v),3),round(max(v),3),round(sum(r['total_s'] for r in a),2))
if __name__=='__main__': report()
