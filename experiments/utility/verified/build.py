from pathlib import Path
import subprocess,json,tempfile,sys
root=Path(__file__).resolve().parents[3]
with tempfile.TemporaryDirectory() as d:
    f=Path(d)/'overlay.json'
    f.write_text(json.dumps({'Replace':{str(root/'proof/loop333_test.go'):str(Path(__file__).resolve().with_name('worker_test.go'))}}))
    subprocess.run(['go','test','-vet=off','-overlay',f,'-tags','zkfed_width64 zkfed_rank9 zkfed_packed_statement','-c','-o',Path(sys.argv[1]).resolve()],cwd=root/'proof',check=True)
