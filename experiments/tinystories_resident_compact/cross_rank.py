"""Try a same-size bundle from the other trajectory and the other verification key."""
from pathlib import Path
import sys
from run import verify_run

work = Path(sys.argv[1]).resolve()
for rank, other in ((5, 8), (8, 5)):
    def step(r):
        return work / f"run{r}/submissions/client-7/step-0"
    binary = work / f"compact{rank}"
    vk = work / f"keys{rank}/vk.bin"
    statement = step(rank) / "statement.bin"
    proof = step(rank) / "decoder.bin"
    verify_run([binary, "verify-linked", vk, statement, proof])
    verify_run([binary, "verify-linked", vk, statement, step(other)/"decoder.bin"], reject=True)
    verify_run([binary, "verify-linked", work/f"keys{other}/vk.bin", statement, proof], reject=True)
    print("passed", rank)
