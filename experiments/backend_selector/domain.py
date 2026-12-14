"""Evaluate the already fitted model on a separate FFT stress panel."""
import csv
import json
import sys
from pathlib import Path

from analyze import ROOT, FEATURES, evaluate, parse, require, validate, write

STRESS = {(16,2):(20,), (16,4):(10,11), (16,8):(5,)}

if __name__ == '__main__':
    if len(sys.argv)>1:
        lines = Path(sys.argv[1]).read_text().splitlines()
        require(lines.count('PASS')==3 and not any('FAIL' in s for s in lines), 'failed stress test')
        rows = parse(lines)
    else:
        with (ROOT/'stress_trials.csv').open() as f:
            rows = list(csv.DictReader(f))
    groups = validate(rows,STRESS)
    model = json.loads((ROOT/'coefficients.json').read_text())
    _,_,results = evaluate(groups,[model[k] for k in FEATURES])
    for row in results:
        row['split']='stress'
    if len(sys.argv)>1:
        write('stress_trials.csv',rows)
    write('stress.csv',results)
    print((ROOT/'stress.csv').read_text())
