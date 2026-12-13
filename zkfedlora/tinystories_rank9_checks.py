"""Negative controls for the first round after a rank-nine lift."""
import os
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from .decoder_rank_bench import verify_failure
from .decoder_round_smoke import write_json
from .phase5_bench import append_csv
from .tinystories_federated_bench import read_json


def check(root, work, output):
    d = work/"round-6"
    tool = root/"switch9"
    local = root/"local9/vk.bin"
    env = dict(os.environ, GOMAXPROCS="4", ZKFED_ROUND_REUSE_PARAMETERS="1")
    rows = []

    def reject(label, args, reason):
        verify_failure(list(map(str, [tool, *args])), env, reason)
        rows.append(dict(case=label, diagnostic=reason, rejected=1))

    def verify(plan, submissions):
        return ["verify-decoder-round", local, plan, submissions, d/"result.json"]

    with TemporaryDirectory() as tmp:
        changed = Path(tmp)/"plan.json"
        previous = read_json(root/"rank-lift-audit-8/plan.json")
        for field in ("parent_state", "initial_adapter"):
            write_json(changed, {**read_json(d/"plan.json"), field:previous[field]})
            reject("stale_"+field, verify(changed, d/"submissions"), "accepted 0")
        subs = Path(tmp)/"submitted"
        shutil.copytree(d/"submissions", subs)
        step = subs/"client-7/step-1"
        adapter = read_json(step/"adapter.json")
        # A is row-major: mutate the final entry of the new ninth row.
        adapter["a"][-1] += 1
        write_json(step/"adapter.json", adapter)
        reject("changed_ninth_row", verify(d/"plan.json", subs), "local_step_1_adapter_mismatch")
        adapter["a"] = adapter["a"][:-64]
        adapter["b"] = [v for i,v in enumerate(adapter["b"]) if i%9!=8]
        write_json(step/"adapter.json", adapter)
        reject("truncated_to_eight", verify(d/"plan.json", subs), "local_step_1_invalid_adapter")
        shutil.copyfile(d/"submissions/client-7/step-1/adapter.json", step/"adapter.json")
        shutil.copyfile(root/"rank-lift-audit-8/submissions/client-7/step-1/decoder.bin", step/"decoder.bin")
        reject("rank_eight_bundle", verify(d/"plan.json", subs), "local_step_1_invalid_proof")
    append_csv(output/"negative_checks.csv", rows)


if __name__ == "__main__":
    check(*(Path(p).resolve() for p in sys.argv[1:]))
