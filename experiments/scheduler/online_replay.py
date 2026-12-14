"""Trace replay with one loaded mode, a fixed proof family and a switching oracle."""
import csv
import sys
from online import Online
from schedule import fit, traces


def compatible(a,b):
    return (a=='flat') == (b=='flat')


def optimal(cost, loads):
    # Best path ending at each mode. Only this baseline reads future rows.
    states = {m:(loads[m]+v[0],(m,)) for m,v in cost.items()}
    for i in range(1,len(next(iter(cost.values())))):
        states = {m:min((value+v[i]+(loads[m] if last!=m else 0),path+(m,))
                        for last,(value,path) in states.items() if compatible(last,m))
                  for m,v in cost.items()}
    return min(states.values())


def bill(path,cost,loads):
    return sum(cost[m][i]+(loads[m] if i==0 or path[i-1]!=m else 0)
               for i,m in enumerate(path))


def feedback(agent,cost,loads,rss):
    path = []
    while agent.remaining:
        m = agent.select()
        i = len(path)
        agent.observe(cost[m][i],rss[m][i],loads[m] if not path or path[-1]!=m else 0)
        path.append(m)
    return tuple(path)


def compare(profile,cost,loads,rss,mib,groups=False):
    n = len(next(iter(cost.values())))
    agent = Online(profile,mib,n,groups=groups)
    eligible = {m:cost[m] for m in agent.costs}
    best,oracle = optimal(eligible,loads)
    static = agent.options[0]['mode']
    paths = {m:(m,)*n for m in eligible}
    paths.update(static=(static,)*n,online=feedback(agent,eligible,loads,rss),oracle=oracle)
    two = Online(profile,mib,n,groups=groups,confirmations=2)
    paths['confirm2'] = feedback(two,eligible,loads,rss)
    for label,path in paths.items():
        total = bill(path,eligible,loads)
        yield dict(policy=label,path='|'.join(path),total_s=round(total,6),
                   switches=sum(a!=b for a,b in zip(path,path[1:])),
                   peak_kib=max(rss[m][i] for i,m in enumerate(path)),
                   excess_pct=round(100*(total/best-1),4))


def replay():
    rows = traces()
    profile = fit(rows,4)
    loads = {m:p['startup'] for m,p in profile.items()}
    rss = {m:[int(r['peak_kib']) for r in v[4:]] for m,v in rows.items()}
    scales = {'observed':[1]*4, 'single_spike':[3,1,1,1], 'persistent':[3]*4}
    for mib in (3072,4096,6144):
        for scenario,multipliers in scales.items():
            cost = {m:[float(r['wall_s'])*(multipliers[i] if m=='tree1' else 1)
                       for i,r in enumerate(v[4:])] for m,v in rows.items()}
            for row in compare(profile,cost,loads,rss,mib):
                yield dict(mib=mib,scenario=scenario,**row)


def output(rows):
    rows = list(rows)
    w = csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)


if __name__ == '__main__':
    output(replay())
