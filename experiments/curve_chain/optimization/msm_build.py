"""Build the short-digest variant without changing installed dependencies."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from recursion_profile import reuse


def build(out):
    proof=Path(__file__).resolve().parents[3]/'proof'
    dep='github.com/consensys/gnark'
    version,path=subprocess.check_output(['go','list','-m','-f','{{.Version}} {{.Dir}}',dep],
                                         cwd=proof,text=True).strip().split(' ',1)
    if version!='v0.16.5':
        raise ValueError(version)
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)/'proof'
        local=Path(tmp)/'gnark'
        shutil.copytree(proof,work)
        shutil.copytree(path,local)
        subprocess.run(['go','mod','edit',f'-replace={dep}={local}'],cwd=work,check=True)
        for p in work.glob('curve_*test.go'):
            p.write_text(p.read_text().replace('zkfed_rank5','zkfed_rank8',1))
        # Only use the two gnark changes. Keep the full outer setup and prover.
        w=work/'curve_window_test.go'
        for p,source in reuse(local,w,w.read_text(),{}).items():
            if p!=w:
                p.chmod(0o600)
                p.write_text(source)
        subprocess.run(['go','test','-c','-tags',
                        'zkfed_width64,zkfed_packed_statement,zkfed_sequence8,zkfed_rank8',
                        '-o',str(out),'.'],cwd=work,check=True)


if __name__=='__main__':
    build(Path(sys.argv[1]).resolve())
