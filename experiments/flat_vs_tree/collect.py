"""Export only public evidence and per-process observations from a fresh run."""
import json
import shutil
import sys
from pathlib import Path

from chain import require, verify
from compare import compare, read, save
from flat import tree


def collect(d, out):
    out.mkdir()
    for file in ('flat.pin', 'flat.json'):
        shutil.copyfile(d/file, out/file)
    compare(d, out, d)
    t = d/'control'
    control = json.loads((t/'bundle.json').read_text())
    pin = (t/'pin').read_text().strip()
    require(control['anchor']['rounds'] == tree('original-27601')[0]['anchor']['rounds'],
            'different control trajectory')
    verify(d, control, pin)
    for name in ('bundle.json', 'nodes.csv', 'pin'):
        shutil.copyfile(t/name, out/('control_'+name))
    rss = []
    for mode, folder, shapes in [('flat', d, ('4-4','4-5','5-5')), ('tree', t, ('4-5','5-4','5-5'))]:
        for shape in shapes:
            rss.append(dict(mode=mode, shape=shape, nodes=len((folder/(shape+'.txt')).read_text().split()),
                            peak_kib=int((folder/(shape+'.rss')).read_text())))
    save(out/'rss.csv', rss)
    rows = read(out/'control_nodes.csv')
    print('control', {k:sum(int(n[k]) for n in rows) for k in ('prove_us','verify_us','bytes')})
    print(rss)


if __name__ == '__main__':
    collect(*(Path(p).resolve() for p in sys.argv[1:]))
