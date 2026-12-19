"""Time existing CPU methods without changing their arithmetic or module cache."""
import shutil
from pathlib import Path
import subprocess
import sys

work = Path(sys.argv[1]).resolve()
module = subprocess.check_output(['go','list','-m','-f','{{.Dir}}','github.com/consensys/gnark'],text=True).strip()
source = Path(module)/'backend/groth16/bn254/prove.go'
lines = source.read_text().splitlines(True)
count = 0
for i,line in enumerate(lines):
    for name in ('computeH','multiExpG1','multiExpG2'):
        if line.startswith('func (pk *ProvingKey) '+name+'('):
            size = 'pk.Domain.Cardinality' if name=='computeH' else 'len(bases)'
            lines[i] += ('stamp := time.Now()\n'
                         'defer func(){fmt.Printf("PHASE,'+name+',%d,%d,%d\\n",'+size+
                         ',stamp.UnixNano(),time.Since(stamp).Nanoseconds())}()\n')
            count += 1
if count!=3:
    raise RuntimeError('unexpected gnark methods')
local = work/'timed_gnark'
shutil.copytree(module,local)
dest = local/source.relative_to(module)
dest.chmod(0o600)
dest.write_text(''.join(lines))
for ext in ('mod','sum'):
    shutil.copyfile('go.'+ext,work/('timed.'+ext))
subprocess.run(['go','mod','edit','-modfile='+str(work/'timed.mod'),
                '-replace=github.com/consensys/gnark='+str(local)],check=True)
