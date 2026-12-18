"""Verify rounds 6-8 for v_proj after the standalone 8->9 admission."""
import os
import sys
from pathlib import Path

from .decoder_round_parallel_bench import sha256
from .decoder_round_smoke import write_json
from .decoder_smoke import matrix
from .phase5_bench import append_csv, profiled_child
from .resident_prover import resident_decoder_prover
from .statement import StepContext
from .tinystories_adaptive import ROOT
from .tinystories_aggregation_loop import THRESHOLD, finalize_round
from .tinystories_alignment_long_horizon import csv_rows
from .tinystories_federated_bench import encoded, read_json
from .tinystories_joint_projection_audit import run_proofs
from .tinystories_projection_bench import projection_witness
from .tinystories_rank9_tail import run as simulate


class Audit:
    def __init__(self, root, work, output):
        self.work, self.output = work, output
        self.tool, self.local, self.agg = root/"switch9", root/"local9", root/"gram9"
        self.base = root/"rank-lift-audit-8/base.json"
        self.env = dict(os.environ, GOMAXPROCS="8", ZKFED_ROUND_REUSE_PARAMETERS="1")
        self.tasks = []


    def command(self, *args):
        return profiled_child([str(self.tool), *map(str,args)], self.env)

    def start(self, plan):
        if plan != read_json(ROOT/"results/aggregation_scale/rank9_authorization.json"):
            raise RuntimeError("rank-nine authorization differs from the archived checkpoint")
        self.plan = plan
        for i in range(6,10):
            (self.work/f"round-{i}").mkdir()
        write_json(self.work/"round-6/plan.json", plan)
        self.keys = {k: sha256(p/"vk.bin") for k,p in (("local",self.local),("gram",self.agg))}
        write_json(self.output/"keys.json", self.keys)

    def observe(self, name, client, step, loss, start, x, g, result):
        if name != "v_proj":
            return
        n = self.plan["round"]
        suffix = Path(f"client-{client}/step-{step}")
        private = self.work/"private"/f"round-{n}"/suffix
        public = self.work/f"round-{n}"/"submissions"/suffix
        private.mkdir(parents=True)
        public.mkdir(parents=True)
        context, witness = private/"context.bin", private/"witness.json"
        stmt, bundle = public/"statement.bin", public/"decoder.bin"
        context.write_bytes(StepContext(bytes.fromhex(self.plan["run_id"]), n, client, step,
                                        bytes.fromhex(self.plan["parent_state"])).encode())
        base = matrix(read_json(self.base), 64)
        write_json(witness, projection_witness(base, start, x, g, result))
        write_json(public/"adapter.json", encoded(result.updated))
        self.command("projection-statement", context, witness, stmt)
        self.tasks.append((stmt, witness, bundle, dict(layer=name, round=n, client=client, step=step,
                                                       loss=loss, dense_reference_equal=1)))

    def finalize(self, number, terminals, choice):
        if self.plan["round"] != number or len(self.tasks) != 8:
            raise RuntimeError("incomplete client schedule")
        run_proofs({"v_proj":[self.worker]}, self.tasks, self.output)
        self.tasks.clear()
        schedule = dict(version="zkfedlora/decoder-schedule/v3", round=number+1,
                        **{k:self.plan[k] for k in ("min_accepted","local_steps","clients")})
        current = self.work/f"round-{number}"
        nxt = self.work/f"round-{number+1}/plan.json"
        write_json(current/"schedule.json",schedule)
        candidate, receipt = finalize_round(
            self.command, self.local, self.agg, self.base, current, current/"private",
            current/"schedule.json", nxt, terminals, "gram", rank=9,
            candidate_builder=lambda *_: encoded(choice[0]))
        if candidate != choice[0] or receipt["raw_squared_residual"] != choice[1]:
            raise RuntimeError("certificate mismatch")
        append_csv(self.output/"verified.csv", [receipt])
        self.plan = read_json(nxt)

    def replay(self):
        schedule = self.work/"chain.json"
        anchor = ROOT/"results/aggregation_scale/rank9_authorization.json"
        plan = read_json(anchor)
        keys = {"local": sha256(self.local/"vk.bin"), "gram": sha256(self.agg/"vk.bin")}
        if keys != read_json(self.output/"keys.json"):
            raise RuntimeError("rank-nine verification keys changed")
        options = {k:plan[k] for k in ("min_accepted","local_steps","clients")}
        rounds = [dict(version="zkfedlora/decoder-schedule/v3", round=i, **options) for i in (7,8)]
        write_json(schedule, dict(version="zkfedlora/decoder-chain/v3", rounds=rounds))
        report, elapsed, _ = self.command("verify-aggregation-chain", self.local/"vk.bin", self.agg/"vk.bin",
                                          anchor, schedule, THRESHOLD, self.work)
        head = read_json(self.work/"round-9/plan.json")["parent_state"]
        if f"ACCEPT CHAIN 3 rounds, head round 8 state {head}" not in report:
            raise RuntimeError(report)
        if csv_rows(self.output/"rank9_tail.csv") != csv_rows(ROOT/"results/aggregation_scale/rank9_tail.csv"):
            raise RuntimeError("numerical reference mismatch")
        write_json(self.output/"replay.json", dict(layer="v_proj", rounds=[6,7,8], verified=True,
                   parent="standalone round 5", head=head, replay_ms=elapsed))


def run(root, work, output):
    work.mkdir()
    output.mkdir()
    audit = Audit(root, work, output)
    with resident_decoder_prover(audit.tool, audit.local, env=audit.env, projection=True) as worker:
        audit.worker = worker
        simulate(root, output, audit)
    audit.replay()


if __name__ == "__main__":
    run(*(Path(p).resolve() for p in sys.argv[1:]))
