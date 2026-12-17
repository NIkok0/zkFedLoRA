"""Paired effects of client assignment conditional on the same capacity mix."""
import json
import sys
from pathlib import Path
from statistics import mean

from ablation_replay import ALL, CASES, REPS, permute
from adaptive_summary import training
from dynamic_summary import audit as audit_chain
from tree import require
from mix_control import CONTROLS


def check_seed(sample, seed):
    ref = sample['spectral']['schedules']
    for mode in ALL:
        for n,(p,source) in enumerate(zip(sample[mode]['schedules'],ref,strict=True),2):
            if mode.startswith(('shuffle','balanced_random')):
                require(p==permute(mode,source,seed,n),'permutation differs')
            if mode.startswith('shuffle') or mode=='reverse':
                require(all(sorted(a)==sorted(b) for a,b in zip(p,source)),'mix changed')
            if mode.startswith('balanced_random'):
                require(all(sorted(a)==list('4555') for a in p),'unbalanced')
    return {mode:mean(sample[key]['nll'] for key in ALL if key.startswith(mode))
            for mode in CASES}


def compare(root):
    runs,means,starts,draws = {},{},{},set()
    for seed in (27602,27603,27604):
        folder = root if seed==27602 else root/str(seed)
        sample,starts[seed],draw = training(folder/'replay.log',seed,ALL)
        draws.add(draw)
        extra,initial,split=training(folder/'mix.log',seed,CONTROLS)
        require(initial==starts[seed] and split==draw,'unmatched mix control')
        for mode,entry in extra.items():
            for number,row in enumerate(entry['schedules'],2):
                require(row==permute('shuffle'+mode[-1],['2458']*4,seed,number),'mix permutation')
        sample.update(extra)
        runs[seed]=sample
        means[seed]=check_seed(sample,seed)
        means[seed]['mixed_random']=mean(extra[k]['nll'] for k in CONTROLS)
    require(len(draws)==1 and len(set(starts.values()))==3,'seed control')
    stats={}
    for mode in CASES+('mixed_random',):
        deltas = [s['spectral']-s[mode] for s in means.values()]
        stats[mode]=dict(mean_nll=mean(s[mode] for s in means.values()),
                         spectral_minus_control=deltas,mean_delta=mean(deltas),
                         spectral_wins=sum(d<0 for d in deltas))
    mix = [p for run in runs.values() for row in run['spectral']['schedules'] for p in row]
    # A telescoping comparison of observed means, not causal attribution.
    steps = {}
    order = ('fixed','mixed_random','balanced_random','shuffle','spectral')
    for a,b in zip(order,order[1:]):
        diff = [v[b]-v[a] for v in means.values()]
        steps[b+'_minus_'+a]=dict(deltas=diff,mean_delta=mean(diff),wins=sum(d<0 for d in diff))
    return dict(steps=steps,training=runs,seed_means=means,comparison=stats,repetitions=REPS,
                balanced_count=sum(sorted(p)==list('4555') for p in mix),groups=len(mix))


if __name__=='__main__':
    root=Path(sys.argv[1])
    report=compare(root)
    report['proof']=audit_chain(root,CASES,adaptive=True)
    print(json.dumps(report,indent=2,allow_nan=False))
