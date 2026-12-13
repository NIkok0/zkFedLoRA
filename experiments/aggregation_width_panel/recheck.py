"""Independently re-read proofs, cross-check input hashes and challenge the public budget."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

from collect import read, shape, constraints, summarize, save


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def recheck(work):
    trials = read(work/"trials.csv")
    cases = read(work/"fixtures.csv")
    counts, _ = constraints(read(work/"grid.csv"))
    summarize(cases, trials, counts)
    for case in cases:
        width, rank, n = shape(case)
        label = str(width) if rank == 4 else f"{width}r{rank}"
        d = work/f"case-{label}"
        plan = json.loads((d/"plan.json").read_text())
        below = json.loads((d/"below.json").read_text())
        if (digest(d/"plan.json") != case["plan_sha256"] or digest(d/"upper.json") != case["inputs_sha256"]
                or int(plan["max_squared_residual"]) != int(case["threshold"])
                or below != dict(plan, max_squared_residual=str(int(case["upper"])-1))):
            raise ValueError("changed trial inputs")
        for row in trials:
            if shape(row) != shape(case):
                continue
            mode, trial = row["mode"], int(row["trial"])
            proof = d/f"{mode}-{trial-1}.bin"
            key = work/f"keys-{label}-{mode}/vk.bin"
            if proof.stat().st_size != int(row["proof_bytes"]):
                raise ValueError("incorrect proof size")
            for name in ("plan", "below"):
                cmd = [work/f"tool{width}-{rank}", "verify-aggregation-error", key, d/"receipt.json",
                       d/f"{name}.json", d/"candidate.json", proof]
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
                if name == "plan":
                    if p.returncode or "ACCEPT AGGREGATION ERROR" not in p.stdout:
                        raise ValueError("proof rejected")
                elif p.returncode <= 0 or "invalid aggregation error proof" not in p.stderr:
                    raise ValueError("unexpected negative test result")
            yield dict(width=width, rank=rank, clients=n, mode=mode, trial=trial,
                       vk_sha256=digest(key), proof_sha256=digest(proof), verified=1, below_rejected=1)


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    save(root/"recheck.csv", list(recheck(root)))
