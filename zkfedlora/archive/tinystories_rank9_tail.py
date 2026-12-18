"""Re-authorize the standalone rank-eight lift, then continue numerically."""
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from .decoder_round_parallel_bench import sha256
from .decoder_round_smoke import write_json
from .phase5_bench import append_csv
from .tinystories_adaptive import ROOT
from .tinystories_aggregation_loop import DENOMINATOR, THRESHOLD
from .tinystories_alignment_long_horizon import csv_rows
from .tinystories_alignment_replication import aggregate
from .tinystories_federated_bench import encoded, read_json
from .tinystories_joint_projection import LAYERS, joint_inputs, joint_initial, joint_nll, joint_terminals
from .tinystories_rank_lift import lift_value_target


def run(root, output, audit=None):
    seed = 20261212
    source = root/"rank-lift-audit-8"
    vk = root/"min8keys/vk.bin"
    pins = {row["vk_sha256"] for row in csv_rows(ROOT/"results/tinystories_mandatory/rank8.csv") if row["joint"]=="1"}
    if pins != {sha256(vk)}:
        raise RuntimeError("wrong minimum-rank verification key")
    with TemporaryDirectory() as tmp:
        d = Path(tmp)
        shutil.copytree(source/"submissions", d/"submissions")
        for src, dst in (("result.json","result.json"), ("lift-plan.json","aggregation-plan.json"),
                         ("lift-candidate.json","candidate.json")):
            shutil.copyfile(source/src, d/dst)
        shutil.copyfile(root/"min8bench/proof-0-True.bin", d/"aggregation-proof.bin")
        previous = read_json(source/"plan.json")
        schedule = {key: previous[key] for key in ("clients","min_accepted","local_steps")}
        write_json(d/"schedule", dict(version="zkfedlora/decoder-schedule/v3", round=6, **schedule))
        subprocess.run([root/"minimum8", "plan-next-lifted-round", root/"joint-value-rank8-keys/vk.bin",
                        vk, source/"plan.json", d, d/"schedule", str(THRESHOLD), d/"next"],
                       check=True, env=dict(os.environ, GOMAXPROCS="3"))
        successor = read_json(d/"next")
        if successor["initial_adapter"] != read_json(source/"lift-plan.json")["candidate_digest"]:
            raise RuntimeError("successor mismatch")
    if audit:
        audit.start(successor)
    model_dir = root/"tiny-stories-1m"

    def load(rank):
        return joint_inputs(model_dir, model_dir/"TinyStoriesV2-GPT4-valid.txt",
                            ROOT/"results/tinystories_alignment_long_horizon", 2, ranks=dict(out_proj=4,v_proj=rank))

    model, proj, bases, draws, heldout, _ = load(8)
    adapters = joint_initial(seed, proj)
    rows = []
    feasible = True
    for number in range(1,9):
        if number == 5 and encoded(adapters["v_proj"]) != read_json(source/"initial.json"):
            raise RuntimeError("rank-eight input mismatch")
        terminals = joint_terminals(model, proj, bases, adapters, draws[seed], number,
                                    observe=audit.observe if audit and number >= 6 else lambda *args: None)
        choices = {n: aggregate("aligned", terminals[n])[:2] for n in LAYERS}
        if number == 5:
            archived = read_json(source/"lift-witness.json")
            if [encoded(v) for v in terminals["v_proj"]] != archived["clients"]:
                raise RuntimeError("admitted rank-eight terminal values changed")
            choices["v_proj"] = lift_value_target(terminals["v_proj"],8)
            if encoded(choices["v_proj"][0]) != read_json(source/"lift-candidate.json"):
                raise RuntimeError("rank-nine start differs from certified candidate")
            model, proj, bases, draws, heldout, _ = load(9)
        if audit and number >= 6:
            audit.finalize(number, terminals["v_proj"], choices["v_proj"])
        adapters = {n: choices[n][0] for n in LAYERS}
        if number >= 5:
            ok = max(c[1] for c in choices.values()) <= THRESHOLD
            feasible &= ok
            rows.append(dict(seed=seed, round=number, v_input=8 if number==5 else 9,
                             v_output=9, v_error=math.sqrt(choices["v_proj"][1])/DENOMINATOR,
                             out_error=math.sqrt(choices["out_proj"][1])/DENOMINATOR,
                             within=int(ok), feasible_since_lift=int(feasible),
                             heldout_nll=joint_nll(model, proj, adapters, heldout)))
    append_csv(output/"rank9_tail.csv", rows)
    write_json(output/"rank9_authorization.json", successor)


if __name__ == "__main__":
    run(*(Path(s).resolve() for s in sys.argv[1:]))
