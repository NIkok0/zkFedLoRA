"""Compare both statement hash versions for the same width-eight training fixture."""

import argparse
import csv
import hashlib
import json
import os
import platform
from pathlib import Path
from tempfile import TemporaryDirectory

from .decoder_baseline_bench import run
from .decoder_constraint_bench import profile
from .decoder_rank_bench import verify_failure
from .phase5_bench import append_csv, profiled_child


def matching_training_fixture(fixtures) -> str:
    normalized = []
    for fixture in fixtures:
        witness = json.loads((fixture / "witness.json").read_text(encoding="utf-8"))
        witness.pop("salt")
        tokens = json.loads((fixture / "membership.json").read_text(encoding="utf-8"))["tokens"]
        model = json.loads((fixture / "model.json").read_text(encoding="utf-8"))
        normalized.append(dict(witness=witness, tokens=tokens, model=model))
    if any(fixture != normalized[0] for fixture in normalized[1:]):
        raise RuntimeError("statement versions use different arithmetic inputs or outputs")
    return hashlib.sha256(json.dumps(normalized[0], sort_keys=True).encode()).hexdigest()


def check_fixtures(fixtures: dict[str, Path], binaries: dict[str, Path], keys: dict[str, dict],
                   env: dict[str, str]) -> str:
    digest = matching_training_fixture(fixtures.values())
    for name, fixture in fixtures.items():
        other = "sha256" if name == "poseidon2" else "poseidon2"
        verify_failure([str(binaries[other]), "verify-decoder-baseline", str(keys[other]["plain-low-rank"] / "vk.bin"),
                        str(fixture / "plan.bin"), str(fixture / "statement.bin"), str(fixture / "missing.bin")],
                       env, "invalid decoder statement framing")
    fixture = fixtures["poseidon2"]
    raw = bytearray((fixture / "statement.bin").read_bytes())
    raw[-65:-33] = b"\xff" * 32
    malformed = fixture / "non-canonical.bin"
    malformed.write_bytes(raw)
    verify_failure([str(binaries["poseidon2"]), "verify-decoder-baseline",
                    str(keys["poseidon2"]["plain-low-rank"] / "vk.bin"), str(fixture / "plan.bin"),
                    str(malformed), str(fixture / "missing.bin")], env, "non-canonical Poseidon2 statement digest")
    return digest


def main(args: argparse.Namespace) -> None:
    if platform.system() != "Linux" or not 1 <= args.samples <= 20 or args.threads < 1:
        raise ValueError("expected Linux, 1–20 samples and positive thread count")
    args.output.mkdir()
    env = {**os.environ, "GOMAXPROCS": str(args.threads), "ZKFED_PROFILE_DECODER": "1",
           "ZKFED_DECODER_MATRIX": "low-rank-batched"}
    env.pop("ZKFED_PROFILE_RSS", None)
    binaries = {"poseidon2": args.poseidon.resolve(), "sha256": args.sha.resolve()}
    keys = {
        "poseidon2": {"plain-low-rank": args.poseidon_plain_keys.resolve(),
                      "linked-low-rank-batched": args.poseidon_linked_keys.resolve()},
        "sha256": {"plain-low-rank": args.sha_plain_keys.resolve(),
                   "linked-low-rank-batched": args.sha_linked_keys.resolve()},
    }
    artifacts = {**binaries, **{
        f"{version}/{mode}/{part}": root / part for version, modes in keys.items() for mode, root in modes.items()
        for part in ("circuit.bin", "pk.bin", "vk.bin")
    }}
    digests = {}
    for name, artifact in artifacts.items():
        with artifact.open("rb") as file:
            digests[name] = hashlib.file_digest(file, "sha256").hexdigest()
    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), platform.machine())
    with TemporaryDirectory(prefix="zkfed-decoder-statement-") as directory:
        work = Path(directory)
        fixtures = {name: work / f"fixture-{name}" for name in binaries}
        for name, binary in binaries.items():
            profiled_child([str(binary), "decoder-fixture", str(fixtures[name])], env)
        digest = check_fixtures(fixtures, binaries, keys, env)
        metadata = {"cpu": cpu, "kernel": platform.release(), "gomaxprocs": args.threads,
                    "mode_order": {name: list(modes) for name, modes in keys.items()},
                    "samples_per_mode": args.samples, "warmups_per_mode": 1, "sha256": digests,
                    "normalized_fixture_sha256": digest}
        (args.output / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        for name, binary in binaries.items():
            lane, scratch = args.output / name, work / name
            lane.mkdir()
            scratch.mkdir()
            run(binary, lane, args.samples, scratch, keys[name], env, fixture=fixtures[name])
            with (lane / "proof_medians.csv").open(encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            for row in rows:
                mode = "linked" if row["mode"].startswith("linked-") else row["mode"]
                stages = profile(binary, 8, mode, env)
                if stages[-1]["cumulative"] != int(row["constraints"]):
                    raise RuntimeError("profile does not match the verified proving circuit")
                append_csv(args.output / "constraints.csv", [{"statement_hash": name, **stage} for stage in stages])
            append_csv(args.output / "comparison.csv", [{"statement_hash": name, **row} for row in rows])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("sha", "poseidon", "sha-plain-keys", "sha-linked-keys", "poseidon-plain-keys",
                     "poseidon-linked-keys", "output"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    main(parser.parse_args())
