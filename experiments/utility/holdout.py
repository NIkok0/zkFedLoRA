"""P3.2.16 and P3.2.17: evaluate the committed protocol, with no timing-dependent fitting."""
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import mean,median
import sys

from activation_stats import records
from analyze import save
from joint_scale import MEASURED,counts,dispatch

PLAN = Path(__file__).with_name('holdout.json')
HASH = '7b84ecd81f173b19af18042e68f90ff6215d9d8222a8a257917464b6cf2e2ffb'
DISAGREEMENT = PLAN.with_name('disagreement.json')
DISAGREEMENT_HASH = '84237f404eedf9afbd3bdd0cf7b1f7076d1b067dfae48c92859de1e91eab1c78'
CONFIG = json.loads(PLAN.read_bytes())
SHAPES = tuple(map(tuple,CONFIG['shapes']))
N = CONFIG['paired_trials']
MODES = ('dense','shared')
POLICIES = (*MODES,'arithmetic','fft','oracle')
RAW = 'width rank clients mode trial constraints domain prove_ms verify_ms proof_bytes'.split()
DETAIL = ('width rank clients dense_domain shared_domain dense_ms shared_ms '
          'arithmetic fft oracle arithmetic_regret fft_regret fft_pair_wins').split()
SUMMARY = 'policy wins mean_regret max_regret sum_medians_ms total_prove_ms passes'.split()


def protocol(study):
    if study not in ('holdout','disagreement'):
        raise ValueError('unknown study')
    if study=='holdout':
        return PLAN,SHAPES,{}
    data = DISAGREEMENT.read_bytes()
    if sha256(data).hexdigest()!=DISAGREEMENT_HASH:
        raise ValueError('disagreement protocol changed')
    cfg = json.loads(data)
    # The estimand, trial count and pass criteria must remain identical across panels.
    if any(cfg[k]!=v for k,v in CONFIG.items() if k not in ('shapes','study','base','synthetic_seed_base')):
        raise ValueError('incompatible protocols')
    shapes = tuple(map(tuple,cfg['shapes']))
    if set(shapes)&set(SHAPES):
        raise ValueError('previously timed shape')
    return DISAGREEMENT,shapes,dict(zip(shapes,cfg['dense_shared_constraints'],strict=True))


def validate(rows, study='holdout'):
    _,shapes,screen = protocol(study)
    if sha256(PLAN.read_bytes()).hexdigest()!=HASH:
        raise ValueError('protocol changed')
    if len(set(shapes))!=6 or set(shapes)&set(MEASURED):
        raise ValueError('overlapping shapes')
    panels = {s:{m:[] for m in MODES} for s in shapes}
    expected = ((s,j,MODES[(j+p)%2]) for s in shapes for j in range(N+1) for p in (0,1))
    for r,(s,j,m) in zip(rows,expected,strict=True):
        if (list(r)!=RAW or tuple(int(r[k]) for k in RAW[:3])!=s or
            int(r['trial'])!=j or r['mode']!=m):
            raise ValueError('unexpected shape, order or trial')
        c,d = int(r['constraints']),int(r['domain'])
        if (c<=0 or d!=1<<(c-1).bit_length() or int(r['proof_bytes'])!=196 or
            not all(0<float(r[k]) and isfinite(float(r[k])) for k in ('prove_ms','verify_ms'))):
            raise ValueError('invalid metadata')
        if screen and c!=screen[s][MODES.index(m)]:
            raise ValueError('constraints differ from pre-timing screen')
        panel = panels[s][m]
        if panel and panel[0][:2]!=(c,d):
            raise ValueError('circuit changed')
        panel.append((c,d,float(r['prove_ms'])))
    return panels


def passed(avg,worst):
    return avg<CONFIG['strict_mean_limit'] and worst<CONFIG['strict_max_limit']


def evaluate(rows, drop=None, study='holdout'):
    if drop is not None and drop not in range(1,N+1):
        raise ValueError('invalid paired trial')
    results = {k:[] for k in POLICIES}
    details = []
    for s,panel in validate(rows,study).items():
        domains = [panel[m][0][1] for m in MODES]
        arithmetic = dispatch(*s)
        fft = 'dense' if domains[0]<domains[1] else 'shared'
        if study=='disagreement' and (domains[0]!=domains[1] or (arithmetic,fft)!=MODES):
            raise ValueError('expected same-domain disagreement')
        times = {m:[x[2] for i,x in enumerate(panel[m][1:],1) if i!=drop] for m in MODES}
        med = {m:median(times[m]) for m in MODES}
        oracle = min(MODES,key=med.get)
        choices = dict(dense='dense',shared='shared',arithmetic=arithmetic,fft=fft,oracle=oracle)
        for policy,m in choices.items():
            results[policy].append((med[m]/med[oracle]-1,med[m],sum(times[m])))
        wins = sum(t==min(a,b) for t,a,b in zip(times[fft],*times.values(),strict=True))
        details.append((*s,*domains,*med.values(),arithmetic,fft,oracle,
                        results['arithmetic'][-1][0],results['fft'][-1][0],wins))
    summary = []
    for policy,values in results.items():
        regret,meds,totals = zip(*values)
        avg,worst = mean(regret),max(regret)
        summary.append((policy,regret.count(0),avg,worst,sum(meds),sum(totals),int(passed(avg,worst))))
    return details,summary


def sensitivity(rows, study='holdout'):
    # Secondary diagnostic only. Remove the same seed from both arms in every shape.
    for j in range(1,N+1):
        for row in evaluate(rows,drop=j,study=study)[1]:
            yield (j,*row)


DIAGNOSTICS = ('width rank clients k dense_mult shared_mult dense_constraints shared_constraints '
               'shared_first_wins shared_second_wins paired_ties shared_over_dense_minus_one '
               'min_leave_one_out_delta max_leave_one_out_delta').split()


def diagnostics(rows):
    """Additional descriptions of the disagreement panel, without reselecting paths."""
    for s,panel in validate(rows,'disagreement').items():
        d,g = [[x[2] for x in panel[m][1:]] for m in MODES]
        pairs = list(zip(d,g,strict=True))
        # Trial one starts with shared. Both arms drop the same trial.
        wins = [sum(y<x for x,y in pairs[i::2]) for i in (0,1)]
        ratios = [median(g[:i]+g[i+1:])/median(d[:i]+d[i+1:])-1 for i in range(N)]
        yield (*s,s[1]*(s[2]+1),*counts(*s)[:2],*(panel[m][0][0] for m in MODES),
               *wins,sum(x==y for x,y in pairs),median(g)/median(d)-1,min(ratios),max(ratios))


if __name__=='__main__':
    folder = Path(sys.argv[1])
    study = sys.argv[2] if len(sys.argv)>2 else 'holdout'
    plan,shapes,_ = protocol(study)
    if (folder/'protocol.json').read_bytes()!=plan.read_bytes():
        raise ValueError('experiment protocol mismatch')
    rows = [r for s in shapes for r in records(folder/('scale_%d_%d_%d.csv'%s))]
    details,summary = evaluate(rows,study=study)
    save(folder,f'{study}_raw.csv',RAW,([r[k] for k in RAW] for r in rows))
    save(folder,f'{study}_shapes.csv',DETAIL,details)
    save(folder,f'{study}_summary.csv',SUMMARY,summary)
    save(folder,f'{study}_sensitivity.csv',['dropped_trial',*SUMMARY],sensitivity(rows,study))
    if study=='disagreement':
        save(folder,'disagreement_diagnostics.csv',DIAGNOSTICS,diagnostics(rows))
    for row in summary:
        print(*row)
