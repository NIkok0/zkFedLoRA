"""Rebuild the pinned P2.7.6.5 round-two v_proj statements."""
import base64
import hashlib
import json
import sys
from pathlib import Path
from chain import plans, require, digest

def prepare(d):
    source=Path(__file__).resolve().parents[1]/'hierarchical_proofs/panels/original-27601'
    b=json.loads((source/'bundle.json').read_text())
    a=b['anchor']
    require(digest(a)==(source/'pin').read_text().strip(),'anchor')
    groups,_=plans(a,b['schedule'],d)
    vk=base64.b64decode(b['keys']['5-5'],validate=True)
    require(hashlib.sha256(vk).hexdigest()==a['vk']['5-5'],'key')
    (d/'inner.vk').write_bytes(vk)
    for i in range(5):
        node=f'2-v_proj-{i}'
        require(node in groups['5-5'],'shape')
        (d/(node+'.proof')).write_bytes(base64.b64decode(b['proofs'][node],validate=True))

if __name__=='__main__':
    prepare(Path(sys.argv[1]))
