"""Select a static layout without reading proof timings, then audit all arms."""
import json
import sys
from pathlib import Path
from statistics import median

from range_summary import summary as audit
from tree import log, require

# Flattened round-major leaf indices, in the order of inclusion.
ORDER = (0, 4, 9, 1, 5, 8, 2, 6, 10, 3, 7, 11)


def layout(rows, count, masked=True):
    require([r[1:] for r in rows if r[0]=='batch-count'] ==
            ([[str(count)]] if masked else []), 'count')
    slots = [tuple(map(int,r[1:])) for r in rows if r[0]=='batch-slot']
    require(slots == sorted(divmod(i,4) for i in ORDER[:count]), 'layout')


def select(root):
    shapes = []
    for i in range(13):
        rows = log(root/f'sweep{i}.log','Window2101')
        layout(rows,i)
        (span,n,fft), = [map(int,r[1:]) for r in rows if r[0]=='shape']
        require(span==3 and fft==1<<(n+6).bit_length(), 'FFT')
        shapes.append([n,fft])
    chosen = max(i for i,(_,fft) in enumerate(shapes) if fft==shapes[0][1])
    require(2<=chosen<12, 'no interior layout supporting restart control')
    return chosen,shapes


def summary(root):
    chosen,shapes = select(root)
    slots = ORDER[:chosen]
    result = audit(root,mixed=slots)
    result['arms']['hybrid'] = f'{chosen} batch + {12-chosen} bits'
    result['batch_slots_zero_based'] = [divmod(i,4) for i in slots]
    result['sweep_constraints_fft'] = shapes
    schemes = result['schemes']
    for mode,i in [('full',0),('hybrid',chosen),('shared',12)]:
        layout(log(root/mode/'outer.log','Window2101'),i,mode=='hybrid')
        v = schemes[mode]
        require([v['outer_constraints'],v['fft']]==shapes[i], 'shape drift')
        v['serial_reduction_pct_vs_bits'] = 100*(1-v['median_serial_s']/schemes['full']['median_serial_s'])
        v['sum_groups_s'] = sum(x[mode+'_groups_s'] for x in result['cases'].values())
        for x in result['cases'].values():
            x[mode]['serial_reduction_pct_vs_bits'] = 100*(1-x[mode]['serial_s']/x['full']['serial_s'])
            inner = x['full_groups_s']-x[mode+'_groups_s']
            outer = x[mode]['outer_median_s']-x['full']['outer_median_s']
            x[mode].update(group_saving_s=inner, outer_penalty_s=outer, net_saving_s=inner-outer)
            if mode!='full':
                diffs = [inner+a-b for a in x['full']['outer_s'] for b in x[mode]['outer_s']]
                x[mode]['observed_net_range_s'] = [min(diffs),max(diffs)]
        savings = [x[mode]['net_saving_s'] for x in result['cases'].values()]
        v['paired_wins'] = sum(t>0 for t in savings)
        v['paired_median_saving_s'] = median(savings)
    return result


if __name__=='__main__':
    root = Path(sys.argv[1])
    if sys.argv[2:]==['--select']:
        print(select(root)[0])
    else:
        print(json.dumps(summary(root),indent=2,allow_nan=False))
