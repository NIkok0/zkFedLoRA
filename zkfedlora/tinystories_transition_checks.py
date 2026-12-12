"""Replay transition authorization with invalid rank policies and stale state."""
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from .decoder_rank_bench import verify_failure
from .decoder_round_smoke import write_json
from .phase5_bench import append_csv
from .tinystories_aggregation_loop import THRESHOLD
from .tinystories_federated_bench import read_json


def run(root, work, output):
    env = dict(os.environ, GOMAXPROCS="4", ZKFED_ROUND_REUSE_PARAMETERS="1")
    v = work / "v_proj/round-3"
    out = work / "out_proj/round-3"
    next_round = work / "v_proj/round-4"
    rows = []
    with TemporaryDirectory() as tmp:
        unexpected = Path(tmp) / "unauthorized.json"

        def reject(label, args, message):
            verify_failure(list(map(str, args)), env, message)
            if unexpected.exists():
                raise RuntimeError("unauthorized plan published")
            rows.append(dict(case=label, rejected=1, diagnostic=message))

        def plan(d, mode, threshold):
            local = "joint-value-keys" if d == v else "closing-real-keys/linked"
            gram = "rank-lift-keys-5" if d == v else "aggregation-closed-loop/gram-keys"
            return [root / "switch4", mode, root / local / "vk.bin", root / gram / "vk.bin",
                    d / "plan.json", d, work / "schedule-4.json", threshold, unexpected]

        reject("lift_as_fixed", plan(v, "plan-next-aggregation-round", THRESHOLD), "fixed-rank chain")
        reject("fixed_as_lift", plan(out, "plan-next-lifted-round", THRESHOLD), "requires a lifted")
        reject("relaxed_cap", plan(v, "plan-next-lifted-round", THRESHOLD+1), "threshold differs")
        for field in ("initial_adapter", "parent_state"):
            changed = Path(tmp) / "changed.json"
            stale = read_json(v / "plan.json")[field]
            write_json(changed, {**read_json(next_round / "plan.json"), field: stale})
            reject("stale_"+field, [root / "switch5", "verify-decoder-round", root / "switch-local5/vk.bin",
                                    changed, next_round / "submissions", next_round / "result.json"],
                   "round needs 4 valid clients, accepted 0")
    append_csv(output, rows)


if __name__ == "__main__":
    run(*(Path(p).resolve() for p in sys.argv[1:]))
