"""Linux, one serial timing process per shape. Resume complete shapes only."""
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import random
from statistics import median
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT/"experiments/results/utility/release_audit/three"
ARMS = ("dense","separate","shared")
SHAPES = ((64,4,2),(128,2,2),(64,8,10),(64,8,11))
ORDERS = [list(x) for x in itertools.permutations(range(3))]
random.Random(33500).shuffle(ORDERS)
ORDERS = [[0,1,2],*ORDERS]


def report(shape, value):
    assert (value["width"],value["capacity"],value["clients"]) == shape
    assert value["order"]==ORDERS
    rows = value["trials"]
    assert [(x["trial"],x["position"],x["arm"]) for x in rows]==[
        (j,p,ARMS[k]) for j,order in enumerate(ORDERS) for p,k in enumerate(order)]
    assert all(x["verified"] and x["wrong_key_rejected"] and x["prove_ms"]>0
               and x["verify_ms"]>0 and x["proof_bytes"]>0 for x in rows)
    for j in range(7):
        assert len({x["public_sha256"] for x in rows if x["trial"]==j})==1
    circuits = {c["arm"]: c for c in value["circuits"]}
    for c in circuits.values():
        assert c["domain"] == 1 << (c["constraints"]-1).bit_length()
        assert c["compile_s"]>0 and c["setup_s"]>0
    d,r,n = shape
    k = (n+1)*r
    saving = circuits["separate"]["constraints"]-circuits["shared"]["constraints"]
    by_arm = {a:sorted((x for x in rows if x["trial"] and x["arm"]==a),
                       key=lambda x:x["trial"]) for a in ARMS}
    for a in ARMS:
        times = [x["prove_ms"] for x in by_arm[a]]
        ratios = [x/y["prove_ms"] for x,y in zip(times,by_arm["shared"])]
        assert len(ratios)==6
        # Sensitivity to any single matched trial. No iid timing assumption.
        loo = [median(ratios[:i]+ratios[i+1:]) for i in range(len(ratios))]
        # Enumerate every ordered bootstrap sample of six matched triples.
        # Inverse empirical CDF at .025 and .975. Descriptive on a single host.
        boot = sorted(median(values) for values in itertools.product(ratios,repeat=6))
        yield dict(width=d,capacity=r,clients=n,**circuits[a],prove_median_ms=median(times),
                   verify_median_ms=median(x["verify_ms"] for x in by_arm[a]),
                   paired_over_shared_median=median(ratios),minimum=min(ratios),maximum=max(ratios),
                   leave_one_out_low=min(loo),leave_one_out_high=max(loo),
                   bootstrap_low=boot[(len(boot)-1)//40],
                   bootstrap_high=boot[(39*len(boot)-1)//40],
                   proof_bytes=by_arm[a][0]["proof_bytes"],
                   expected_reuse_saving=d*k*(k+1)//2,
                   measured_reuse_saving=saving,
                   process_peak_kib=value["peak_rss_kib"])


def run(shape):
    d,r,n = shape
    stem = f"{d}-{r}-{n}"
    target = OUT/f"{stem}.json"
    if not target.exists():
        with tempfile.TemporaryDirectory() as tmp:
            overlay = Path(tmp)/"overlay.json"
            overlay.write_text(json.dumps({"Replace":{str(ROOT/"proof/three335_test.go"):
                                                   str(HERE/"three_test.go")}}))
            exe = Path(tmp)/"three"
            subprocess.run(["go","test","-buildvcs=false","-vet=off","-overlay",overlay,
                            "-tags",f"zkfed_width{d} zkfed_rank{r} zkfed_packed_statement",
                            "-c","-o",exe],cwd=ROOT/"proof",check=True)
            partial = OUT/(stem+".partial")
            if partial.exists():
                partial.rename(OUT/(stem+"."+hashlib.sha256(partial.read_bytes()).hexdigest()[:12]+".incomplete"))
            env = dict(os.environ,THREE_LOG=str(partial),THREE_CLIENTS=str(n),THREE_ORDER=json.dumps(ORDERS))
            subprocess.run([exe,"-test.run=^TestThreeArms$","-test.timeout=2h","-test.v"],env=env,check=True)
            data = json.loads(partial.read_text())
            data.update(executable=hashlib.sha256(exe.read_bytes()).hexdigest(),threads=env["GOMAXPROCS"],
                        go=subprocess.check_output(["go","version"],text=True).strip(),
                        cpu=next(s.split(":")[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                                 if s.startswith("model name")),heap=env.get("GOMEMLIMIT","off"),
                        gc=env.get("GOGC","100"),python=platform.python_version())
            assert len(list(report(shape,data)))==3
            partial.write_text(json.dumps(data,sort_keys=True,indent=2)+"\n")
            partial.replace(target)
    return list(report(shape,json.loads(target.read_text())))


if __name__=="__main__":
    if sys.argv[1:] not in ([],["--report-only"]):
        raise SystemExit("usage: three.py [--report-only]")
    report_only = bool(sys.argv[1:])
    if not __debug__ or (not report_only and os.environ.get("GOMAXPROCS")!="4"):
        raise RuntimeError("requires assertions and GOMAXPROCS=4")
    if report_only:
        missing = [shape for shape in SHAPES if not (OUT/("%s-%s-%s.json"%shape)).is_file()]
        if missing:
            raise SystemExit(f"incomplete shapes {missing}, will not start a benchmark")
    OUT.mkdir(exist_ok=True,parents=True)
    result = []
    for shape in SHAPES:
        print("shape",shape,flush=True)
        result.extend(run(shape))
        if report_only and shape!=SHAPES[-1]:
            continue
        tmp = OUT/"summary.tmp"
        with tmp.open("w") as f:
            writer = csv.DictWriter(f,fieldnames=result[0],lineterminator="\n")
            writer.writeheader()
            writer.writerows(result)
        tmp.replace(OUT/"summary.csv")
