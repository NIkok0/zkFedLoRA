"""Log fresh public-only verification in an isolated checkout of a pinned commit."""
import csv
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
from pathlib import Path

BASE = "2dfa50644d0e761c9b35c0b34572df8308c9397e"
root, bins, out = [Path(x).resolve() for x in sys.argv[1:]]
if not __debug__:
    raise RuntimeError("Python assertions required")
def git(*args):
    return subprocess.check_output(["git", "-C", root, *args], text=True).strip()
assert git("rev-parse", "HEAD") == BASE and not git("status", "--porcelain")
for name in ("verified", "transfer"):
    sys.path.insert(0, str(root / "experiments/utility" / name))
import loop
import paired

out.mkdir(exist_ok=True, parents=True)
os.environ["GOMAXPROCS"] = "4"
info = dict(source=BASE, python=platform.python_version(), go=subprocess.check_output(
    ["go", "version"], text=True).strip(), threads=4, cpu=next(line.split(":")[1].strip()
    for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name")),
    binary_sha256={k: hashlib.sha256((bins/k).read_bytes()).hexdigest()
                   for k in ("worker", "w64", "w128", "w256")})
original = loop.Worker.call
def observe(self, **query):
    assert "proof" in query and "key" in query and "witness" not in query
    answer = original(self, **query)
    assert answer["ok"] and answer["digest"] == loop.fingerprint(query["proof"])
    assert answer["verify_ms"] > 0 and query["expected"] != "0"*64
    # The pinned worker returns only after rejecting state=1 and commitment=0.
    rows.append(dict(proof_sha256=answer["digest"], vk_sha256=loop.fingerprint(query["key"]),
                     verify_ms=answer["verify_ms"], accepted=1, rejected_state=1, rejected_metric=1))
    return answer
loop.Worker.call = observe
for name in ("verified", "transfer"):
    rows = []
    if name == "verified":
        loop.main(str(bins/"worker"))
    else:
        paired.main(str(bins), False)
    assert len(rows) == len({r["proof_sha256"] for r in rows}) == 96
    assert len({r["vk_sha256"] for r in rows}) == (2 if name == "verified" else 6)
    times = [r["verify_ms"] for r in rows]
    info[name] = dict(verified=len(rows), mean_ms=statistics.mean(times),
                      median_ms=statistics.median(times), rejected_per_control=len(rows))
    tmp = out/f"{name}.tmp"
    with tmp.open("w",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(out/f"{name}.csv")
assert not git("status", "--porcelain")
(out/"public.json").write_text(json.dumps(info, indent=2)+"\n")
print(info)
