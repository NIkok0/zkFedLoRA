"""Compare a public authorization vector with one BW6-761 field element."""
import csv
import sys
from pathlib import Path
from statistics import median

from scale import seconds


def records(path, test):
    lines = path.read_text().splitlines()
    if not any(line.startswith('--- PASS: Test' + test + ' ') for line in lines):
        raise ValueError(path)
    return [line.split() for line in lines if line.strip()]


def metrics(folder, n):
    old = records(folder/'outer.log', 'Outer292')
    new = records(folder/'digest.log', 'Digest294')
    records(folder/'verify.log', 'Verify294')
    controls = {'swap-pairs', 'duplicate-pair', 'omitted-tail', 'wrong-proof', 'alias-with-rehashed-root'}
    if n > 5:
        controls.add('cross-round-pair')
    if controls != {r[1] for r in new if r[0] == 'rejected'}:
        raise ValueError('control set')
    row = dict(n=n)
    for label, log, arity, proof, key in [
        ('vector', old, n, 'outer.proof', 'outer.vk'),
        ('digest', new, 1, 'public/digest.proof', 'public/digest.vk')
    ]:
        count, = [int(r[2]) for r in log if r[:2] == ['outer','constraints'] and int(r[4]) == arity]
        setup, = [seconds(r[1]) for r in log if r[0] == 'setup']
        times = [seconds(r[1]) for r in log if r[0] == 'prove']
        if len(times) != 3:
            raise ValueError('expected three proving samples')
        proof_bytes = (folder/proof).stat().st_size
        row.update({label+'_'+k:v for k,v in dict(
            constraints=count, setup_s=setup, prove_s=median(times),
            peak_KiB=max(int(r[-1]) for r in log if 'peakKiB' in r),
            proof_B=proof_bytes, vk_B=(folder/key).stat().st_size,
            public_B=48*arity, warm_B=proof_bytes+48*arity,
            cold_B=proof_bytes+48*arity+(folder/key).stat().st_size
        ).items()})
    if (folder/'public/root.bin').stat().st_size != 48:
        raise ValueError('root length')
    row['vector_compact_B'] = row['vector_proof_B'] + 32*n
    row['vector_json_B'] = row['vector_proof_B'] + (folder/'auth.json').stat().st_size
    for sweep in ['forward','reverse']:
        data = records(folder/(sweep+'.log'), 'Verify294')
        pairs = [tuple(map(int, r[1:])) for r in data if r[0] == 'PAIR']
        if [i for i,x,y in pairs if x > 0 and y > 0] != list(range(50)):
            raise ValueError('incomplete pairs')
        row[sweep+'_vector_ms'] = median(x for _,x,y in pairs)/1e6
        row[sweep+'_digest_ms'] = median(y for _,x,y in pairs)/1e6
        row[sweep+'_speedup'] = median(x/y for _,x,y in pairs)
        row[sweep+'_wins'] = sum(x>y for _,x,y in pairs)
    return row


if __name__ == '__main__':
    root = Path(sys.argv[1])
    records(root/'anchor.log', 'Anchor294')
    rows = [metrics(root/str(n), n) for n in (4,8,16,32)]
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
