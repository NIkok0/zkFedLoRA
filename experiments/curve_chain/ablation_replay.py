"""P2.10.10 matched counterfactual schedules on the spectral reference path."""
import random
import time

from adaptive_replay import OPTIONS, select

from profiles import ABLATION as CASES
REPS = 4
ALL = CASES + tuple(f'{name}{rep}' for rep in range(1,REPS)
                    for name in ('shuffle','balanced_random'))


def worst(ranks,energy):
    candidates = [p for p in OPTIONS if sorted(p)==sorted(ranks)]
    return min(candidates,key=lambda p:sum(sum(row[:r]) for r,row in zip(p,energy)))


def permute(name,source,seed,number):
    rep = int(name[-1]) if name[-1].isdigit() else 0
    rng = random.Random(f'p21010/{seed}/{number}/{rep}')
    result = []
    for p in source:
        slots = sorted(p if name.startswith('shuffle') else '4555')
        rng.shuffle(slots)
        result.append(''.join(slots))
    return result


def selector():
    reference = {}
    def allocate(mode,seed,number,state,batch,keys):
        start = time.perf_counter()
        if mode=='spectral':
            reverse = []
            def observe(ranks,energy):
                reverse.append(''.join(map(str,worst(ranks,energy))))
            policies = select(mode,seed,number,state,batch,keys,observe=observe)
            reference[seed,number] = policies,reverse
            return policies
        source,reverse = reference[seed,number]
        if mode=='reverse':
            result = reverse
        elif mode=='fixed':
            result = ['2458']*4
        else:
            result = permute(mode,source,seed,number)
        print('selection_s',mode,number,time.perf_counter()-start,flush=True)
        return result
    return allocate
