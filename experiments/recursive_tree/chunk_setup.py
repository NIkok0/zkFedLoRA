"""Go build overlay for the two BN254 Setup batch calls. Leave module cache intact."""
import json
import subprocess
import sys
from pathlib import Path

root=Path(subprocess.check_output(['go','list','-f','{{.Dir}}',
    'github.com/consensys/gnark/backend/groth16/bn254'],text=True).strip())
source=root/'setup.go'
text=source.read_text()
for k in (1,2):
    old=f'g{k}PointsAff := curve.BatchScalarMultiplicationG{k}(&g{k}, g{k}Scalars)'
    if text.count(old)!=1:
        raise ValueError('unexpected gnark version')
    text=text.replace(old,f'''g{k}PointsAff := make([]curve.G{k}Affine, len(g{k}Scalars))
    for lo:=0; lo<len(g{k}Scalars); lo+=262144 {{
        hi:=min(lo+262144,len(g{k}Scalars))
        copy(g{k}PointsAff[lo:hi],curve.BatchScalarMultiplicationG{k}(&g{k},g{k}Scalars[lo:hi]))
    }}''')
target=Path(sys.argv[1]).resolve()/'chunked.go'
target.write_text(text)
print(json.dumps(dict(Replace={str(source):str(target)})))
