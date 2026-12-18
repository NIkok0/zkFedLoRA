"""Try a valid upper-only proof on the exact mandatory lift plan."""
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from .decoder_rank_bench import verify_failure
from .phase5_bench import append_csv
from .tinystories_aggregation_loop import THRESHOLD
from .tinystories_federated_bench import read_json
from .tinystories_svd_chain import policy, require_minimum_domain
from .tinystories_joint_projection_audit import canonical_hash


def run(root, work, output):
    domain = read_json(output/"domain.json")
    require_minimum_domain(domain)
    old = read_json(root/"svd-results/domain.json")
    keys = policy(root, True)
    env = dict(os.environ, GOMAXPROCS="3", ZKFED_ROUND_REUSE_PARAMETERS="1")
    records = []
    for name, changed in [("old_domain", old), ("old_key", dict(domain, keys=old["keys"])),
                          ("previous_version", dict(domain, version=old["version"]))]:
        try:
            require_minimum_domain(changed)
        except ValueError:
            records.append(dict(case=name, rejected=1))
        else:
            raise RuntimeError("accepted downgraded policy")

    with TemporaryDirectory() as tmp:
        d = Path(tmp)/"lift"
        shutil.copytree(work/"v_proj/round-1", d)
        if read_json(d/"plan.json")["run_id"] != canonical_hash(domain):
            raise RuntimeError("wrong test run")
        proof = d/"aggregation-proof.bin"
        proof.unlink()
        tool = root/"minimum"
        upper = policy(root)["4-5"]
        subprocess.run([tool, "prove-aggregation-error", upper, d/"aggregation-plan.json",
                        d/"private/aggregation-witness.json", proof], check=True, env=env,
                       stdout=subprocess.DEVNULL)
        def advance(key, out):
            return list(map(str, [tool, "plan-next-lifted-round", keys["v4"]/"vk.bin", key/"vk.bin",
                                  d/"plan.json", d, work/"schedule-2.json", THRESHOLD, out]))
        # Positive control: the old relation accepts the exact same plan.
        control = Path(tmp)/"control.json"
        subprocess.run(advance(upper, control), check=True, env=env, stdout=subprocess.DEVNULL)
        if read_json(control) != read_json(work/"v_proj/round-2/plan.json"):
            raise RuntimeError("upper-only control did not recreate the successor")
        bad = Path(tmp)/"unexpected.json"
        verify_failure(advance(keys["4-5"], bad), env, "invalid aggregation error proof")
        if bad.exists():
            raise RuntimeError("unauthorized plan written")
        records.append(dict(case="same_plan_upper_only_certificate", rejected=1))
    append_csv(output/"policy_checks.csv", records)


if __name__ == "__main__":
    run(*(Path(s).resolve() for s in sys.argv[1:]))
