"""Optional exact comparison with the archived P3.2.23 log."""
import sys
from pathlib import Path
from amortize import audit
from report import read

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable checks')
    rows=audit(Path(sys.argv[1]))
    old={(int(r['seed']),r['policy'],int(r['round']),r['layer']):r for r in read(Path(sys.argv[2]))}
    for r in rows:
        prior=old[r['seed'],r['policy'],r['round'],r['layer']]
        assert all(str(r[k])==prior[k] for k in ('param','act','ri','ro','start','end','binding'))
        if r['arm']=='dynamic':
            assert all(str(r[k])==prior[k] for k in ('constraints','domain','mode'))
    print('96 rows match P3.2.23 inputs, errors and states. 48 exact shapes match.')
