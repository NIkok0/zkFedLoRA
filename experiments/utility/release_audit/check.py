"""Audit a partial checkpoint prefix or check the full supplement without training."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]/"results/utility"
R = ROOT/"release_audit"


def sha(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def read(p):
    d = json.loads(p.read_text())
    assert d["checksum"]==sha(d["data"])
    return d["data"]


def validate(partial=False):
    seen = set()
    for name in ("verified","transfer"):
        public = {}
        for path in sorted((ROOT/name).glob("*-[1234].json")):
            record = read(path)
            rows = record if name=="verified" else sum(record["pairs"].values(), [])
            for row in rows:
                assert row["digest"] not in seen
                seen.add(row["digest"])
                public[row["digest"]]=row["vk"]
        with (R/f"{name}.csv").open() as f:
            receipts = list(csv.DictReader(f))
        assert len(public)==len(receipts)==96
        assert {r["proof_sha256"]:r["vk_sha256"] for r in receipts}==public
        assert all(float(r["verify_ms"])>0 and r["accepted"]==r["rejected_state"]==r["rejected_metric"]=="1"
                   for r in receipts)
    print("public",len(seen),"unique proofs")
    samples = json.loads((R/"windows.json").read_text())
    assert len(samples)==len({s[-1] for s in samples})==len({tuple(s[:2]) for s in samples})==2298
    assert Counter(s[0] for s in samples)=={"stories":2237,"wiki":61}
    with (ROOT/"ablation/windows.csv").open() as f:
        old = list(csv.DictReader(f))
    assert not ({r["window_sha256"] for r in old}&{s[-1] for s in samples})
    assert not ({int(r["dataset_row"]) for r in old}&{s[1] for s in samples if s[0]=="stories"})
    count = 0
    for seed in range(33201,33213):
        src = json.loads((ROOT/f"ablation/{seed}.json").read_text())
        factor = json.loads((ROOT/f"factor_mean/factor-{seed}.json").read_text())
        assert factor["checksum"]==sha([factor["header"],factor["rows"]])
        for j in range(1,5):
            path = R/f"controls/{seed}-{j}.json"
            if partial and not path.exists():
                print("complete contiguous rounds",count)
                return
            obj = json.loads(path.read_text())
            b = obj["body"]
            assert b["pin"]==sha([seed,j,src["checksum"],sha(samples)])
            assert obj["checksum"]==sha(b) and (b["seed"],b["round"])==(seed,j)
            row = src["rows"][j-1]
            fm = factor["rows"][j-1]
            last = read(ROOT/f"verified/{seed}-{j}.json")[-1]
            assert b["delivery"]["head"]==sha([last["state"],last["digest"]])
            assert b["delivery"]["bytes"]==9240 and len(set(b["delivery"]["rejected"]))==4
            for k,scores in b["layers"].items():
                for arm,z in scores.items():
                    if arm in row["results"] or arm=="factor":
                        expected = fm if arm=="factor" else row["results"][arm]
                        assert all(z[key]==expected["layers"][k][key] for key in
                                   ("p","a","pass_p","pass_a","rank","hash"))
                        for key in ("kl","delta"):
                            assert abs(expected[key]-b["domains"]["original"]["utility"][arm][key])<=1e-12
                    assert (z["kp"]*250000<=z["denominator"])==z["pass_p"]
                    assert (z["ka"]*250000<=z["denominator"])==z["pass_a"]
                for sub in b["search"][k]["choices"]:
                    if sub["depth"]==15:
                        assert sub["legacy_hash"]==scores[sub["arm"]]["hash"]
            count+=1
    if not partial:
        check = json.loads((R/"rank_recheck.json").read_text())
        source = json.loads((ROOT/"ablation/33209.json").read_text())["rows"][0]
        row = json.loads((R/"controls/33209-1.json").read_text())["body"]
        cert = row["search"]["v_proj"]["certificate"]
        assert check["checked"] and check["certificate"]==cert
        assert check["binding"]==source["binding"] and check["metric"]==source["metrics"]["v_proj"]
        assert len(cert["upper_checks"])==len(check["sign_variations"])==cert["rank"]==8
        assert all(i==x["index"] and x["above"]==v<i for i,(x,v) in enumerate(
                   zip(cert["upper_checks"],check["sign_variations"]),1))
        lower = cert["trace"]-sum(x["upper"] for x in cert["upper_checks"])
        assert lower==cert["tail_lower_numerator"] and cert["excludes_rank"]
        assert lower*250000-cert["denominator"]==cert["margin_integer"]>0
        winner = row["layers"]["v_proj"]["adaptive"]
        assert winner["rank"]==9 and winner["passed"]
        print("rank record matched (run verify_rank.py with model assets to rederive the matrix)")
    print("checked all",count,"rounds, factor digests, integer decisions, utility and linked heads")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p = argparse.ArgumentParser()
    p.add_argument("--partial",action="store_true")
    validate(p.parse_args().partial)
