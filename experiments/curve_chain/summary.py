"""Run from the output directory after all stages succeed."""
from pathlib import Path
from statistics import median

for stage, test in [('inner','Inner'), ('outer','Outer'), ('bench','Verify')]:
    log = Path(stage + '.log').read_text()
    if f'--- PASS: Test{test}292 ' not in log:
        raise ValueError(stage)
pairs = [tuple(map(int, line.split()[1:])) for line in log.splitlines()
         if line.startswith('PAIR ')]
if [i for i, x, y in pairs if x > 0 and y > 0] != list(range(50)):
    raise ValueError('incomplete benchmark')
for label, values in [
    ('five_ms', [x / 1e6 for _, x, y in pairs]),
    ('one_ms', [y / 1e6 for _, x, y in pairs]),
    ('paired_speedup', [x / y for _, x, y in pairs]),
]:
    print(label, 'median', median(values), 'p95', sorted(values)[47])
print('outer_faster', sum(x > y for _, x, y in pairs), '/', len(pairs))
print('five_bytes', sum(Path(f'inner{i}.proof').stat().st_size for i in range(5)))
print('one_bytes', Path('outer.proof').stat().st_size)
