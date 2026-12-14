"""Check public counts and recompute the matched comparison without the private archive."""
import csv
import json
import math
import sys
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
BUDGET = (4 * 65536**2)**2 // 500**2


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (HERE/name).open("w") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def collect(directory):
    old = [r for r in read(HERE.parent/"tinystories_protocol_cost/payloads.csv") if r["mode"] == "dynamic"]
    training = read(directory/"zk.csv")
    require(training == read(HERE.parent/"tinystories_dynamic_loop/zk.csv") and len(training) == 8,
            "training differs from reference")
    steps, layers, controls = (read(directory/name) for name in ("steps.csv","payloads.csv","controls.csv"))
    require((len(steps),len(layers),len(controls)) == (128,16,6), "incomplete chain")
    require({(r["layer"],r["case"],r["rejected"]) for r in controls} ==
            {(l,c,"1") for l in ("out_proj","v_proj") for c in ("old_certificate","wrong_threshold","old_parent")},
            "negative controls")
    heads, candidates = {}, {}
    rounds = []
    for i, train in enumerate(training,1):
        require(int(train["round"]) == i and int(train["threshold"]) == BUDGET and
                max(int(train["v_sse"]),int(train["out_sse"])) <= BUDGET, "budget")
        if i > 1:
            require(train["start"] == training[i-2]["end"], "disconnected model")
        for layer in ("out_proj","v_proj"):
            row, = [r for r in layers if int(r["round"]) == i and r["layer"] == layer]
            value = layer == "v_proj"
            rank = 5 if value and i > 1 else 4
            require((int(row["r"]),int(row["k"])) == (rank,5 if value else 4), "rank transition")
            require(int(row["lower"]) > BUDGET if value else int(row["lower"]) == 0, "rank floor")
            if i > 1:
                require(row["parent"] == heads[layer] and row["initial"] == candidates[layer], "disconnected state")
            heads[layer], candidates[layer] = row["successor"], row["candidate_hash"]
            group = [s for s in steps if int(s["round"]) == i and s["layer"] == layer]
            require([(int(s["client"]),int(s["step"])) for s in group] ==
                    [(c,t) for c in (7,9,11,13) for t in (0,1)], "step coverage")
            require(all(int(s["rank"]) == rank and int(s["proof_bytes"]) == (8348 if rank==4 else 7452)
                        and 0 < float(s["prove_ms"]) < math.inf for s in group), "proof sizes or timings")
            require(sum(int(s["proof_bytes"]) for s in group) == int(row["bundles"]), "bundle total")
            upload = sum(int(row[f]) for f in ("bundles","statements","uploads_json"))
            publication = sum(int(row[f]) for f in ("plan","receipt","agg_plan","agg_proof","candidate"))
            require((upload,publication,upload+publication) ==
                    tuple(int(row[f]) for f in ("upload","publication","transcript")), "byte accounting")
            require(int(row["agg_proof"]) == 164, "aggregation proof")
        pair = [r for r in layers if int(r["round"]) == i]
        rounds.append(dict(round=i, v_rank=train["input_rank"], next_rank=train["output_rank"],
                           heldout_nll=train["heldout_nll"], perplexity=round(math.exp(float(train["heldout_nll"])),6),
                           upload=sum(int(r["upload"]) for r in pair),
                           transcript=sum(int(r["transcript"]) for r in pair),
                           prove_s=round(sum(float(s["prove_ms"]) for s in steps if int(s["round"])==i)/1000,3)))
    summary = []
    for key in ("bundles","statements","uploads_json","upload","publication","transcript"):
        before, after = (sum(int(r[key]) for r in group) for group in (old,layers))
        summary.append(dict(category=key,archived=before,compact=after,saved_bytes=before-after,
                            reduction_pct=round(100*(1-after/before),4)))
    for rank in (4,5):
        group = [float(r["prove_ms"]) for r in steps if int(r["rank"])==rank]
        print(rank, len(group), median(group), sum(group))
    return rounds, summary


if __name__ == "__main__":
    directory = Path(sys.argv[1]) if len(sys.argv)>1 else HERE
    rounds, summary = collect(directory)
    if directory != HERE:
        for filename in ("zk.csv","steps.csv","payloads.csv","controls.csv"):
            write(filename, read(directory/filename))
        (HERE/"domain.json").write_text(json.dumps(json.loads((directory/"domain.json").read_text()),
                                                 indent=2,sort_keys=True)+"\n")
    write("rounds.csv", rounds)
    write("summary.csv", summary)
