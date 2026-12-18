"""Verify the dynamic transcript and count application payloads with explicit fan-out."""
import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from .decoder_round_parallel_bench import sha256
from .decoder_round_smoke import write_json
from .tinystories_aggregation_loop import CLIENTS, STEPS, THRESHOLD
from .tinystories_federated_bench import read_json
from .tinystories_joint_projection_audit import canonical_hash, genesis_for
from .tinystories_minimum_policy import run
from .tinystories_svd_chain import ROOT, policy, require_minimum_domain


def verify_dynamic(root, loop, tmp):
    domain = read_json(ROOT/"results/tinystories_mandatory/domain.json")
    require_minimum_domain(domain)
    pins = read_json(loop/"pins.json")
    keys = policy(root, True)
    keys["5-5"] = loop/"5-5/keys"
    if any(pins[k] != sha256(p/"vk.bin") for k, p in keys.items()):
        raise ValueError("wrong dynamic keys")
    if any(pins[k] != v for k, v in domain["keys"].items() if k != "5-5"):
        raise ValueError("wrong prefix domain")
    for layer in ("out_proj", "v_proj"):
        expected = genesis_for(layer, canonical_hash(domain), domain["bindings"][layer], domain["options"])
        for i in range(1, 9):
            d = loop/layer/f"round-{i}"
            if read_json(d/"plan.json") != expected:
                raise ValueError("disconnected dynamic plan")
            k = 5 if layer == "v_proj" else 4
            r = 4 if i == 1 else k
            tool = root/"minimum" if r == 4 else loop/"5-5/tool"
            local = keys[f"v{r}" if layer == "v_proj" else "out4"]
            schedule = tmp/f"{layer}-{i}.json"
            nxt = tmp/f"{layer}-{i}-next.json"
            write_json(schedule, dict(version="zkfedlora/decoder-schedule/v3", round=i+1, **domain["options"]))
            run(tool, "plan-next-lifted-round" if r != k else "plan-next-aggregation-round",
                local/"vk.bin", keys[f"{r}-{k}"]/"vk.bin", d/"plan.json", d, schedule, str(THRESHOLD), nxt)
            expected = read_json(nxt)
            if expected != read_json(d/"next.json"):
                raise ValueError("wrong successor")


def count(chain, mode, layer, i):
    d = chain/layer/f"round-{i}"
    inputs = [d/"submissions"/f"client-{c}"/f"step-{s}" for c in CLIENTS for s in range(STEPS)]
    files = dict(bundles="decoder.bin", statements="statement.bin", uploads_json="adapter.json")
    upload = {k: sum((s/f).stat().st_size for s in inputs) for k, f in files.items()}
    files = dict(plan="plan.json", receipt="result.json", agg_plan="aggregation-plan.json",
                 agg_proof="aggregation-proof.bin", candidate="candidate.json")
    published = {k: (d/f).stat().st_size for k, f in files.items()}
    r = 4 if layer == "out_proj" else (8 if mode == "fixed8" else (4 if i == 1 else 5))
    k = 5 if layer == "v_proj" and mode == "dynamic" else r
    for path, size in [(s/"adapter.json", r) for s in inputs]+[(d/"candidate.json", k)]:
        adapter = read_json(path)
        if any(len(adapter[key]) != size*64 for key in ("a", "b")):
            raise ValueError("wrong adapter shape")
    if int(read_json(d/"aggregation-plan.json")["max_squared_residual"]) != THRESHOLD:
        raise ValueError("different budgets")
    return dict(mode=mode, round=i, layer=layer, r=r, k=k, **upload, **published,
                upload=sum(upload.values()), publication=sum(published.values()),
                transcript=sum(upload.values())+sum(published.values()),
                unicast=sum(upload.values())+len(CLIENTS)*sum(published.values()))


def compare(root, loop, work):
    with TemporaryDirectory() as tmp:
        verify_dynamic(root, loop, Path(tmp))
    fixed = read_json(work/"audit/proof_domain.json")
    source = read_json(ROOT/"results/tinystories_mandatory/domain.json")
    if (any(source[k] != fixed[k] for k in ("seed", "rounds", "checkpoint_sha256", "dataset_sha256",
                                            "source_windows_sha256")) or fixed["variant"] != "balanced"):
        raise ValueError("unmatched controls")
    with (work/"audit/chain_audit.csv").open() as f:
        audits = list(csv.DictReader(f))
    if len(audits) != 2 or {a["layer"] for a in audits if a["accepted"] == "1" and a["rounds"] == "8"
                           and a["run_id"] == fixed["joint_run_id"]} != {"out_proj", "v_proj"}:
        raise ValueError("incomplete fixed chain")
    with (work/"payloads.csv").open("x") as f:
        for mode, chain in [("dynamic", loop), ("fixed8", work/"fixed8/chains")]:
            for i in range(1, 9):
                for layer in ("out_proj", "v_proj"):
                    row = count(chain, mode, layer, i)
                    if not f.tell():
                        writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)


if __name__ == "__main__":
    compare(*[Path(x).resolve() for x in sys.argv[1:]])
