"""Chronological replay on rounds 5 through 8, with no refitting."""
import csv
from pathlib import Path
from schedule import MODES, traces, fit, choose

BUDGETS = range(2048, 8193, 256)


def replay(data, margin):
    profile = fit(data, 4, margin)
    for n in range(1,5):
        for warm in (False,True):
            cost = {}
            peak = {}
            for m in MODES:
                rows = data[m][4:4+n]
                peak[m] = max(int(r['peak_kib']) for r in rows)
                cost[m] = sum(float(r['wall_s']) for r in rows)
                if not warm:
                    cost[m] += float(data[m][0]['startup_s'])
            for mib in BUDGETS:
                m = choose(profile,mib,n,warm=warm)['selected']
                feasible = [k for k in MODES if peak[k] <= mib*1024]
                best = min(feasible,key=cost.get,default=None)
                if m is None:
                    status = 'abstained' if best else 'infeasible'
                elif m not in feasible:
                    status = 'over'
                else:
                    status = 'best' if m == best else 'slower'
                safe = status in ('best','slower')
                yield dict(margin_pct=margin, mib=mib, rounds=n, warm=int(warm), selected=m,
                           oracle=best, status=status, actual_s=round(cost[m],6) if m else None,
                           regret_pct=round(100*(cost[m]/cost[best]-1),4) if safe else None)


def save(path, rows):
    with path.open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def evaluate(out):
    data = traces()
    scenarios, summaries = [], []
    for margin in (0,5,10,15,20):
        rows = list(replay(data,margin))
        scenarios.extend(rows)
        counts = {k:sum(r['status']==k for r in rows) for k in
                  ('best','slower','over','abstained','infeasible')}
        regret = [r['regret_pct'] for r in rows if r['regret_pct'] is not None]
        summaries.append(dict(margin_pct=margin, cases=len(rows), **counts,
                              mean_regret_pct=round(sum(regret)/len(regret),4),
                              worst_regret_pct=max(regret)))
    save(out/'scenarios.csv',scenarios)
    save(out/'sensitivity.csv',summaries)


if __name__ == '__main__':
    evaluate(Path(__file__).resolve().parent)
