"""Rebuild the supplemental tables from checksummed records without models."""
from collections import defaultdict
from pathlib import Path
import csv
import hashlib
import json
import math
import statistics as st
import sys

HERE = Path(__file__).resolve().parent
R = HERE.parents[1]/"results/utility/release_audit"
LAYERS = ("out_proj","v_proj")


def sha(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def save(name, rows):
    f = R/f"{name}.tmp"
    with f.open("w") as h:
        writer = csv.DictWriter(h,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    f.replace(R/f"{name}.csv")


def group(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    for values,subset in sorted(groups.items()):
        yield dict(zip(keys,values)),subset


def summarize_controls(records, baseline):
    observations = []
    for key,rows in group(records,["model","seed","round","arm"]):
        assert len(rows)==2 and {r["layer"] for r in rows}==set(LAYERS)
        p,a = (all(r[k] for r in rows) for k in ("pass_p","pass_a"))
        observations.append(dict(**key,p=p,a=a,passed=p and a,layers=sum(r["passed"] for r in rows)))
    accepted = {(r["model"],r["seed"],r["round"]):r["passed"] for r in observations if r["arm"]==baseline}
    out = []
    for key,rows in group(observations,["model","arm"]):
        pairs = [(r["passed"],accepted[r["model"],r["seed"],r["round"]]) for r in rows]
        out.append(dict(**key,rounds=len(rows),passed=sum(r["passed"] for r in rows),
                    layers_passed=sum(r["layers"] for r in rows),only_p=sum(r["p"] and not r["a"] for r in rows),
                    only_a=sum(r["a"] and not r["p"] for r in rows),
                    neither=sum(not (r["a"] or r["p"]) for r in rows),
                    both_methods=pairs.count((True,True)),only_this=pairs.count((True,False)),
                    only_reference=pairs.count((False,True)),neither_method=pairs.count((False,False))))
    return out


def numerical_controls(records, baseline, prefix):
    """One row per method and projection pair, with paired movement checks."""
    rows = []
    for key,items in group(records,["model","seed","round"]):
        by_arm = {}
        for arm,pair in group(items,["arm"]):
            assert len(pair)==2 and len({r["layer"] for r in pair})==2
            for r in pair:
                assert r["pass_p"]==(r["kp"]*250000<=r["denominator"])
                assert r["pass_a"]==(r["ka"]*250000<=r["denominator"])
                assert r["passed"]==(r["pass_a"] and r["pass_p"])
            by_arm[arm["arm"]] = pair
        ref = by_arm[baseline]
        reference = {r["layer"]:r["passed"] for r in ref}
        for arm in ["previous","zero",baseline]:
            pair = by_arm[arm]
            flags = [(r["passed"],reference[r["layer"]]) for r in pair]
            rows.append(dict(**key,arm=arm,passed=int(all(a for a,b in flags)),
                both=flags.count((True,True)),control_only=flags.count((True,False)),
                ref_only=flags.count((False,True)),neither=flags.count((False,False)),
                undefined_target=sum(r["target_norm"]==0 for r in pair),
                undefined_step=sum(r["step_norm"]==0 for r in pair),
                p_max=max(r["p"] for r in pair),a_max=max(r["a"] for r in pair)))
    save(prefix+"_movement",rows)


def controls():
    split = sha(json.loads((R/"windows.json").read_text()))
    deliveries, metrics, domains, layer_scores, depths, trials = [], [], [], [], [], []
    for seed in range(33201,33213):
        src = json.loads((R.parent/f"ablation/{seed}.json").read_text())
        assert sha(src["rows"])==src["checksum"]
        for j in range(1,5):
            saved = json.loads((R/f"controls/{seed}-{j}.json").read_text())
            z = saved["body"]
            assert z["pin"]==sha([seed,j,src["checksum"],split]) and saved["checksum"]==sha(z)
            assert (seed,j)==(z["seed"],z["round"])
            receipt = z["delivery"]
            assert receipt["rejected"]==["length","round","padding","digest"]
            deliveries.append({**receipt,"rejected":"+".join(receipt["rejected"])})
            for k in LAYERS:
                meta = dict(model="P332",seed=seed,round=j,layer=k)
                for arm,c in z["layers"][k].items():
                    assert c["passed"]==(max(c["kp"],c["ka"])*250000<=c["denominator"])
                    metrics.append(dict(**meta,arm=arm,**c))
                audit = z["search"][k]
                assert len(audit["proposals"])==33 and len(audit["choices"])==15
                for c in audit["choices"]:
                    assert c["exact_pass"]==(max(c["kp"],c["ka"])*250000<=c["denominator"])
                    depths.append(dict(**meta,**c))
                trials.extend(dict(**meta,**q) for q in audit["proposals"])
            for domain,ds in z["domains"].items():
                for arm,result in ds["utility"].items():
                    common = dict(domain=domain,arm=arm,seed=seed,round=j)
                    domains.append(dict(**common,kl=result["kl"],abs_nll=abs(result["delta"])))
                    for k,layer in ds["layers"].items():
                        q = layer["squared"][arm]
                        ok = z["layers"][k][arm]["passed"]
                        assert not ok or q<=layer["bound"]+1e-14
                        layer_scores.append(dict(**common,layer=k,rms=math.sqrt(q),
                            eta_upper=layer["eta_upper"],passed=ok,
                            bound_fraction=q/layer["bound"] if ok else None))
    assert len(metrics)==96*9 and len(domains)==3*48*9
    save("matched",summarize_controls(metrics,"adaptive"))
    numerical_controls(metrics,"adaptive","original")
    save("delivery",deliveries)
    contrasts = []
    for key,rows in group(domains,["domain","seed","round"]):
        arm = {x["arm"]:x for x in rows}
        assert len(arm)==9
        if not all(x["pass_p"] for x in metrics if x["seed"]==key["seed"] and
                       x["round"]==key["round"] and x["arm"]=="act"):
            a,b = arm["act"],arm["dual"]
            contrasts.append(dict(**key,act_kl=a["kl"],joint_kl=b["kl"],
                act_abs_nll=a["abs_nll"],joint_abs_nll=b["abs_nll"],
                lower_kl=int(a["kl"]<b["kl"]),lower_abs_nll=int(a["abs_nll"]<b["abs_nll"])))
    save("activation_overruns",contrasts)
    ranked = []
    for key,rows in group(depths,["arm","depth"]):
        assert len(rows)==96
        ranked.append(dict(**key,matched=len(rows),distinct_mean=st.mean(r["distinct"] for r in rows),
            exact_pass=sum(r["exact_pass"] for r in rows),
            both_layers=sum(all(x["exact_pass"] for x in g) for _,g in group(rows,["seed","round"])),
            changed=sum(r["exact_hash"]!=r["legacy_hash"] for r in rows),
            flipped=sum(r["exact_pass"]!=r["legacy_pass"] for r in rows),
            audit_s=round(sum(r["cumulative_audit_s"] for r in rows),6)))
    save("depth",ranked)
    rounding = []
    for d in [0,3,7,15,31]:
        sample = [r for r in trials if r["i"]<d+2]
        rounding.append(dict(depth=d,proposals=len(sample),sufficient=sum(r["margin"]>=0 for r in sample),
                   post_pass=sum(r["post_pass"] for r in sample),
                   lost=sum(r["pre_pass"] and not r["post_pass"] for r in sample),
                   gained=sum(not r["pre_pass"] and r["post_pass"] for r in sample)))
    save("rounding",rounding)
    for keys,filename in [(["domain","arm"],"utility"),(["domain","arm","seed"],"utility_seeds")]:
        output = []
        for key,rows in group(domains,keys):
            output.append(dict(**key,rounds=len(rows),mean_kl=st.mean(r["kl"] for r in rows),
                    worst_kl=max(r["kl"] for r in rows),mean_abs_nll=st.mean(r["abs_nll"] for r in rows),
                    worst_abs_nll=max(r["abs_nll"] for r in rows)))
        save(filename,output)
    def shift(keys):
        output = []
        for key,rows in group(layer_scores,keys):
            accepted = [x["bound_fraction"] for x in rows if x["passed"]]
            output.append(dict(**key,rounds=len(rows),mean_rms=st.mean(r["rms"] for r in rows),
              worst_rms=max(r["rms"] for r in rows),mean_eta=st.mean(r["eta_upper"] for r in rows),
              worst_eta=max(r["eta_upper"] for r in rows),checked=len(accepted),
              worst_bound_fraction=max(accepted,default=None)))
        return output
    save("shift",shift(["domain","arm","layer"]))
    save("shift_seeds",shift(["domain","arm","layer","seed"]))
    print("delivery mean",st.mean(r["total_ms"] for r in deliveries),"max",max(r["total_ms"] for r in deliveries))


def transfer():
    rows = []
    for model in ("neo","b64","b128","b256"):
        for seed in range(33401,33404):
            d = json.loads((R/f"transfer/{model}-{seed}.json").read_text())
            assert d["checksum"]==sha(d["data"]) and len(d["data"])==12
            rows.extend(d["data"])
    save("transfer_controls",summarize_controls(rows,"accepted"))
    numerical_controls(rows,"accepted","transfer")


def fresh():
    import numpy as np
    from scipy.stats import binomtest
    split = sha(json.loads((R/"windows.json").read_text()))
    summary, details = [], []
    for steps in (2,4):
        paired = []
        for seed in range(33501,33513):
            z = json.loads((R/f"fresh/{seed}-{steps}.json").read_text())
            assert z["checksum"]==sha(z["rows"]) and z["split"]==split and z["seed"]==seed and z["steps"]==steps
            assert len(z["rows"])==4 or not z["rows"][-1]["accepted"]
            input_rank = 8
            for j,r in enumerate(z["rows"],1):
                assert r["round"]==j and (j==len(z["rows"]) or r["accepted"])
                assert r["n"]==(4,11,4,11)[j-1] and set(r["layers"])==set(LAYERS)
                ls = list(r["layers"].values())
                for item in ls:
                    attempts = item["tries"]
                    assert 1<=len(attempts)<=5 and attempts[0]==item["fixed"]["dual"]
                    assert [a["rank"] for a in attempts]==list(range(8,8+len(attempts)))
                    assert all(not(a["pass_p"] and a["pass_a"]) for a in attempts[:-1])
                    assert len(attempts)==5 or (attempts[-1]["pass_p"] and attempts[-1]["pass_a"])
                    for a in list(item["fixed"].values())+attempts:
                        for k in ("p","a"):
                            assert a[k]>=0 and math.isfinite(a[k])
                            if a[k]!=.002:
                                assert (a[k]<.002)==a["pass_"+k]
                assert r["accepted"]==all(x["tries"][-1]["pass_p"] and x["tries"][-1]["pass_a"] for x in ls)
                fixed = {arm:all(x["fixed"][arm]["pass_p"] and x["fixed"][arm]["pass_a"] for x in ls)
                         for arm in ("param","act","dual")}
                details.append(dict(steps=steps,seed=seed,round=j,**fixed,adaptive=r["accepted"],
                     retry_layers=sum(len(x["tries"])>1 for x in ls),
                     retry_success=sum(len(x["tries"])>1 and x["tries"][-1]["pass_p"] and
                                       x["tries"][-1]["pass_a"] for x in ls),
                     input_max_rank=input_rank,
                     max_rank=max(x["tries"][-1]["rank"] for x in ls)))
                input_rank = details[-1]["max_rank"]
            paired.append(sum(int(r["dual"])-int(r["param"]) for r in details if r["seed"]==seed
                              and r["steps"]==steps)/len(z["rows"]))
        sub = [r for r in details if r["steps"]==steps]
        completed = sum(r["round"]==4 and r["adaptive"] for r in sub)
        interval = binomtest(completed,12).proportion_ci(.95)
        boot = np.random.default_rng(33500).choice(paired,(10000,12)).mean(axis=1)
        summary.append(dict(steps=steps,seeds=12,completed=completed,ci_low=interval.low,ci_high=interval.high,
           rounds=len(sub),**{k:sum(r[k] for r in sub) for k in ("param","act","dual","adaptive","retry_layers","retry_success")},
           same_rank_rescue=sum(r["dual"] and not (r["param"] or r["act"]) for r in sub),
           max_rank=max(r["max_rank"] for r in sub),
           output_above_nine=sum(r["max_rank"]>9 for r in sub),
           input_only_above_nine=sum(r["input_max_rank"]>9>=r["max_rank"] for r in sub),
           paired_joint_minus_param=st.mean(paired),
           percentile_low=np.quantile(boot,.025),percentile_high=np.quantile(boot,.975)))
    save("fresh_summary",summary)
    save("fresh_rounds",details)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    for name in sys.argv[1:] or ["controls","transfer","fresh"]:
        {"controls":controls, "transfer":transfer, "fresh":fresh}[name]()
