"""Reuse the P333 verifier with capacity 2, two clients and explicit backend."""
from pathlib import Path
import subprocess,json,tempfile,sys
root=Path(__file__).resolve().parents[3]
dest=Path(sys.argv[1]).resolve()
dest.mkdir(exist_ok=True,parents=True)
s=(Path(__file__).resolve().parents[1]/'verified/worker_test.go').read_text()
assert s.count('n == 11')==2
s=s.replace('zkfed_rank9 && zkfed_width64','zkfed_rank2').replace('n != 4 && n != 11','n != 2')
s=s.replace('n == 11','os.Getenv("DENSE334")=="1"')
with tempfile.TemporaryDirectory() as td:
    f=Path(td)/'overlay.json'
    code=f.with_name('loop334_test.go')
    code.write_text(s)
    f.write_text(json.dumps({'Replace':{str(root/'proof/loop334_test.go'):str(code)}}))
    for d in (64,128,256):
        subprocess.run(['go','test','-vet=off','-overlay',f,'-tags',f'zkfed_width{d} zkfed_rank2 zkfed_packed_statement','-c','-o',dest/f'w{d}'],cwd=root/'proof',check=True)
