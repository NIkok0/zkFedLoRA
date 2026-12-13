"""Check a published branch record and the matching client-step measurements."""
from collect import read
from pathlib import Path
import sys

folder = Path(sys.argv[1])
a, = read(folder/"branch.csv")
b, = read(folder/"consumer.csv")
steps = read(folder/"client_steps.csv")
if a["successor"] != b["initial"] or a["rejected_controls"] != "3" or a["seed"] != b["seed"]:
    raise ValueError("branch mismatch")
if len(steps) != 8 or {(int(s["client"]), int(s["step"])) for s in steps} != {
        (c, i) for c in (7, 9, 11, 13) for i in (0, 1)}:
    raise ValueError("missing client updates")
for r in [a, b]:
    if not int(r["upper"]) <= int(r["threshold"]) < int(r["lower"]) or int(r["proof_bytes"]) != 164:
        raise ValueError("invalid certificate measurements")
