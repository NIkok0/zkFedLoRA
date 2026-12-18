"""Build a matching eight-round fixed-8 control from the archived balanced-SVD measurements."""
import sys
from argparse import Namespace
from pathlib import Path

from .decoder_round_smoke import write_json
from .phase5_bench import append_csv
from .tinystories_alignment_long_horizon import csv_rows
from .tinystories_joint_projection_audit import run
from .tinystories_svd_chain import ROOT, SEED


def audit(root, work):
    model = root/"tiny-stories-1m"
    numeric = work/"reference"
    numeric.mkdir()
    rows = csv_rows(ROOT/"tinystories_dynamic_loop/fixed8.csv")
    if [int(r["round"]) for r in rows] != list(range(1, 9)) or any(int(r["seed"]) != SEED for r in rows):
        raise ValueError("unexpected reference")
    write_json(numeric/"environment.json", dict(projection_ranks=dict(out_proj=4, v_proj=8),
                                               audit_rounds=8, audit_seed=SEED))
    append_csv(numeric/"per_split.csv", [dict(seed=SEED, round=r["round"], variant="balanced",
        within_original_bound=r["both_pass"], heldout_nll=r["heldout_nll"],
        v_proj_squared_residual=r["v_sse"], out_proj_squared_residual=r["out_sse"]) for r in rows])
    run(Namespace(model=model, dataset=model/"TinyStoriesV2-GPT4-valid.txt",
        source=ROOT/"results/tinystories_alignment_long_horizon", numeric=numeric,
        work=work/"fixed8", output=work/"audit", threads=8, proof_workers=1,
        tool=root/"switch4", value_tool=root/"joint-projection-prover-rank8",
        local_keys=root/"closing-real-keys/linked", value_keys=root/"joint-value-rank8-keys",
        agg_keys=root/"aggregation-closed-loop/gram-keys", value_agg_keys=root/"joint-gram-rank8-keys"),
        variant="balanced")


if __name__ == "__main__":
    audit(*[Path(x).resolve() for x in sys.argv[1:]])
