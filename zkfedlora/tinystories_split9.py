"""Replay paired archived TinyStories projection steps with two resident provers."""
import argparse
import csv
import hashlib
import os
import re
import subprocess
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from .resident_prover import resident_decoder_prover
from .tinystories_adaptive_cost import cpu_seconds


def check_rejections(root, statement, tmp, env, configs):
    """Use warm-up proofs to test both decoders and each verification layer."""
    baseline, candidate = configs
    split = (tmp / f"{candidate}-0.bin").read_bytes()
    pad = (tmp / f"{baseline}-0.bin").read_bytes()
    # ZTS9 and ZTJ9 contain 18 commitments, the mask point, three scalars, 512
    # response scalars and two lengths. Commitments 10 and 11 are A/B tail.
    tail = 4 + 10 * 32
    matrix = 4 + (19 + 3 + 512) * 32 + 8
    swapped = (split[:tail] + split[tail+32:tail+64] + split[tail:tail+32] + split[tail+64:])

    def flip(i):
        data = bytearray(split)
        data[i] ^= 1
        return data

    other = statement.parent.parent / "step-1" / "statement.bin"
    for tool, blob, public, expected in [
        (candidate, swapped, statement, "invalid linked tensor opening"),
        (candidate, split, other, "invalid linked tensor opening"),
        (candidate, flip(matrix), statement, "invalid LoRA matrix proof"),
        (candidate, flip(-1), statement, "invalid linked Q16 proof"),
        (baseline, split, statement, "invalid linked training frame"),
        (candidate, pad, statement, "invalid linked training frame"),
    ]:
        path = tmp / "negative.bin"
        path.write_bytes(blob)
        key = root / configs[tool] / "vk.bin"
        result = subprocess.run([root/tool, "verify-linked", key, public, path],
                                capture_output=True, env=env, text=True)
        if result.returncode <= 0 or expected not in result.stderr + result.stdout:
            raise ValueError(f"expected rejection {expected}, got {result}")


def run(root, output, rounds=(6,), *, joint=False):
    env = dict(os.environ, GOMAXPROCS="3")
    configs = {"pad9": "local9", "split9": "split9keys"}
    if joint:
        configs = {"split9": "split9keys", "joint9": "split9keys"}
    data = root / "proof9"
    samples = [(r, c, s) for r in rounds for c in (7, 9, 11, 13) for s in range(2)]
    with ExitStack() as stack, TemporaryDirectory() as tmp, output.open("x") as out:
        workers = {tool: stack.enter_context(resident_decoder_prover(
            root/tool, root/key, env=env, projection=True)) for tool, key in configs.items()}
        for trial, (r, c, s) in enumerate([samples[0]] + samples):
            step = Path(f"client-{c}/step-{s}")
            witness = data / "private" / f"round-{r}" / step / "witness.json"
            statement = data / f"round-{r}" / "submissions" / step / "statement.bin"
            digest = hashlib.sha256(statement.read_bytes()).hexdigest()
            for tool in list(configs)[::1 if trial % 2 else -1]:
                worker = workers[tool]
                bundle = Path(tmp) / f"{tool}-{trial}.bin"
                cpu, start = cpu_seconds(worker), perf_counter()
                worker.prove(statement, witness, None, bundle)
                wall, elapsed = perf_counter()-start, cpu_seconds(worker)-cpu
                start = perf_counter()
                result = subprocess.check_output([root/tool, "verify-linked", root/configs[tool]/"vk.bin",
                                                  statement, bundle], env=env, text=True)
                verify = perf_counter()-start
                matrix, arithmetic, size = map(int, re.search(
                    r"ACCEPT LINKED \w+ \(matrix=(\d+) bytes, arithmetic=(\d+) bytes, bundle=(\d+) bytes\)",
                    result).groups())
                if size != bundle.stat().st_size or hashlib.sha256(statement.read_bytes()).hexdigest() != digest:
                    raise ValueError("inconsistent replay")
                if not trial:
                    continue
                row = dict(round=r, client=c, step=s, statement_sha256=digest, tool=tool,
                           threads=3, cpu_s=round(elapsed, 3), wall_s=round(wall, 5),
                           verify_cli_s=round(verify, 5), header_bytes=size-matrix-arithmetic,
                           matrix_bytes=matrix, arithmetic_bytes=arithmetic, proof_bytes=size, verified=1)
                if not out.tell():
                    writer = csv.DictWriter(out, fieldnames=row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                out.flush()
        check_rejections(root, data / f"round-{rounds[0]}" / "submissions/client-7/step-0/statement.bin",
                         Path(tmp), env, configs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("rounds", type=int, nargs="*", default=[6])
    parser.add_argument("--joint", action="store_true", help="Compare separate and joint split proofs")
    args = parser.parse_args()
    run(args.root.resolve(), args.output, args.rounds, joint=args.joint)
