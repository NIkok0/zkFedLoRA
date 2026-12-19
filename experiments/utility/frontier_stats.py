"""Validate P3.2.8 and estimate costs using the older 4/8 menu."""
import sys
from pathlib import Path
import numpy as np
from analyze import interval, save
from constrained import BASE
from frontier import SEEDS, MODES, limit
from joint_cost import costs
from joint_stats import load


def read(folder):
    return load(folder,'frontier',SEEDS,MODES,'joint',limit,MODES[2:])


FIELDS = ('accepted strict mean_rank rank8_rounds nll16 nll32 ppl32 kl32 '
          'upload_bytes download_bytes total_bytes train_cpu agg_cpu '
          'small_proofs large_proofs requires_r5 projected_prove_s projected_verify_s projected_bytes').split()


def metrics(rows,medians):
    ranks = dict(out=4,v=4)
    observed,projected = [],[]
    for r in rows:
        for k,before in ranks.items():
            after = r[k+'_rank']
            observed.append(after)
            if r['accepted']:
                projected.append(medians[before,4 if after==4 else 8])
            ranks[k] = 4 if after==4 else 8
    small,r5 = (sum(r['accepted'] and r[k+'_proof_rank']==n for r in rows for k in ranks)
                for n in (4,5))
    prove,verify,size = np.sum(projected,axis=0) if projected else (0,0,0)
    def total(field):
        return sum(r[field] for r in rows)
    up,down = total('upload_bytes'),total('download_bytes')
    return (total('accepted'),total('passes'),np.mean(observed),
            sum(max(r['out_rank'],r['v_rank'])==8 for r in rows),
            rows[15]['nll'],rows[-1]['nll'],np.exp(rows[-1]['nll']),rows[-1]['kl'],
            up,down,up+down,total('train_cpu'),total('agg_cpu'),
            small,len(projected)-small,r5,prove/1000,verify/1000,size)


def tables(data):
    medians = costs(BASE)
    samples = {g:np.array([metrics(data[s,g],medians) for s in SEEDS]) for g in MODES}
    means = [(g,*samples[g].mean(0)) for g in MODES]
    pairs = []
    for g,base in [('binary','joint'),('fine','joint'),('fine','binary'),('uniform','fine'),
                   ('aware','uniform'),('aware','joint'),('split','aware'),('split','joint'),
                   ('uniform','joint')]:
        for field,diff in zip(FIELDS,(samples[g]-samples[base]).T,strict=True):
            pairs.append((g,base,field,*interval(zip(SEEDS,diff))))
    counts = []
    for g in MODES:
        for k in ('out','v'):
            vals = [r[k+'_rank'] for s in SEEDS for r in data[s,g]]
            counts.append((g,k,*(vals.count(i) for i in range(4,9))))
    return [('summary',['group',*FIELDS],means),
            ('pairs',['group','baseline','metric','n','delta','lo','hi'],pairs),
            ('ranks',['group','layer','r4','r5','r6','r7','r8'],counts)]


if __name__=='__main__':
    folder = Path(sys.argv[1])
    for name,fields,rows in tables(read(folder)):
        save(folder,'frontier_'+name+'.csv',fields,rows)
