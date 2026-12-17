"""Check P2.10.7 exported evidence, including identical six-field headers."""
import json
import sys
from pathlib import Path
from statistics import median

from native_summary import audit_nodes, audit_outer
from tree import log, require

CASES = ('2458', '4582', '8245', '4555', '5554')


def audit(root):
    report, setup, padded, boundary = audit_nodes(root, CASES)
    routing = log(root/'routing.log', 'Routing2107')
    require(routing.count(['routing', '28', '228']) == 1, 'routing')
    rows = log(root/'budget.log', 'Budget2107')
    require([r for r in rows if r[0]=='boundary'] ==
            [r for r in boundary if r[0]=='boundary'], 'radius parity')
    require([r for r in rows if r[0]=='rejected'] ==
            [['rejected', k, 'wrong-total', 'same-total'] for k in CASES], 'retags')
    size, = [list(map(int, r[1:])) for r in rows if r[0]=='shape']
    setup_s, = [int(r[1])/1e9 for r in rows if r[0]=='setup']
    ids = [0,1,2,3,5,6,7,8,19,20,21,22]
    pairs = [r for r in rows if r[0]=='paired']
    require([(r[1],int(r[2])) for r in pairs] == [(k,i) for k in CASES for i in ids], 'pairs')
    results = [s.split() for s in (root/'replay.log').read_text().splitlines()
               if s.startswith('result ')]
    require([r[1] for r in results]==list(CASES), 'results')
    for _, k, total, nll in results:
        v = report[k]
        require(size[1:] == [v['secret'],5] and v['K']==27, 'shape')
        require(sum(v['radii'])==int(total), 'total radius')
        v['heldout_nll'] = float(nll)
        v['shared_groups_s'] = sum(int(r[3]) for r in pairs if r[1]==k)/1e9
    schemes = audit_outer(root, CASES, report, setup, ('folded','shared'), setup_s)
    for mode, data in schemes.items():
        data['group_setup_s'] = data['inner_setup_s'] - setup[5]
        data['total_setup_s'] = data['inner_setup_s'] + data['outer_setup_s']
        data['median_serial_s'] = median(v[mode]['serial_s'] for v in report.values())
        data['median_verify_ms'] = median(v[mode]['verify_ms'] for v in report.values())
    return dict(seed=27602, padded_constraints=padded, shared_constraints=size[0],
                shared_secret=size[1], valid_routes=28, rejected_routes=228,
                schemes=schemes, cases=report)


if __name__ == '__main__':
    print(json.dumps(audit(Path(sys.argv[1])), indent=2, allow_nan=False))
