"""Compile real R1CSs in isolated processes. Resume only with unchanged binaries."""
import csv
import os
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter


def grid(work, widths):
    path = work/"grid.csv"
    done = set()
    if path.exists():
        with path.open() as f:
            done = {(int(a["width"]), int(a["rank"]), int(a["clients"]), a["mode"]) for a in csv.DictReader(f)}
    for w in widths:
        for r in (4, 5, 8):
            for n in (4, 8):
                for mode in ("low-rank", "minimum", "dense"):
                    if (w, r, n, mode) in done:
                        continue
                    cmd = (["profile-minimum-rank", str(n)] if mode == "minimum" else
                           ["profile-aggregation-constraints", mode, str(n)])
                    start = perf_counter()
                    p = subprocess.run([work/f"tool{w}-{r}", *cmd], text=True, capture_output=True,
                                       env=dict(os.environ, ZKFED_PROFILE_RSS="1"))
                    if p.returncode:
                        print(w, r, n, mode, "failed", p.returncode, p.stderr[-300:], flush=True)
                        continue
                    row = dict(width=w, rank=r, clients=n, mode=mode,
                               constraints=int(re.search(r"count=(\d+)", p.stdout)[1]),
                               compile_peak_kib=int(re.search(r"ZKFED_PEAK_RSS_KIB=(\d+)", p.stderr)[1]),
                               compile_seconds=round(perf_counter()-start, 3))
                    with path.open("a") as f:
                        writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                        if not f.tell():
                            writer.writeheader()
                        writer.writerow(row)
                    print(*row.values(), flush=True)


if __name__ == "__main__":
    grid(Path(sys.argv[1]).resolve(), list(map(int, sys.argv[2:])) or (64, 128, 256, 512))
