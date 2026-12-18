"""Count constraints and offline witness coverage, without interpreting a missing witness as feasibility."""
import os
import re
import subprocess
import sys
from pathlib import Path

from .phase5_bench import append_csv
from .tinystories_adaptive import ROOT
from .tinystories_alignment_long_horizon import csv_rows


def count(tool, *args):
    text = subprocess.check_output([tool, *args], text=True, env=dict(os.environ, GOMAXPROCS="2"))
    return int(re.search(r"\bcount=(\d+)", text)[1])


def run(root, output):
    rows = []
    for rank in (4, 8):
        tool = root/f"full{rank}"
        cases = (csv_rows(ROOT/"results/tinystories_svd_chain/lift_bounds.csv") if rank == 4
                 else csv_rows(output/"rank8_coverage.csv"))
        for mode in ("dense", "low-rank"):
            n = count(tool, "profile-aggregation-constraints", mode, "4", str(rank+1))
            rows.append(dict(rank=rank, circuit=mode, terms=0, constraints=n, fit="", total=""))
        for terms, binary in enumerate((root/"one4" if rank==4 else root/"minimum8", root/f"two{rank}", tool), 1):
            n = count(binary, "profile-minimum-rank")
            fits = sum((int(row["columns"])-rank if rank == 4 else int(row["terms"])) <= terms
                       and int(row["shift"]) <= 25 for row in cases)
            rows.append(dict(rank=rank, circuit="minimum", terms=terms, constraints=n, fit=fits, total=len(cases)))
    append_csv(output/"constraints.csv", rows)


if __name__ == "__main__":
    run(*(Path(s).resolve() for s in sys.argv[1:]))
