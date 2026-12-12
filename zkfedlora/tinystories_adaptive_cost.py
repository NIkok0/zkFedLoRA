"""Interleaved resident projection proof timings on Linux, one warm-up per rank."""
import os
import sys
import subprocess
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from .phase5_bench import append_csv
from .resident_prover import resident_decoder_prover


def cpu_seconds(worker):
    fields = Path(f"/proc/{worker.pid}/stat").read_text().rsplit(")", 1)[1].split()
    return (int(fields[11])+int(fields[12]))/os.sysconf("SC_CLK_TCK")


def run(root, output):
    env = dict(os.environ, GOMAXPROCS="3")
    configs = {
        4: ("switch4", "joint-value-keys", "joint-projection-paired-proof", 1),
        5: ("switch5", "switch-local5", "transition2", 4),
        8: ("rank-lift-prover-8", "joint-value-rank8-keys", "joint-value-rank8-proof", 1),
    }
    with ExitStack() as stack, TemporaryDirectory() as tmp:
        workers = {r: stack.enter_context(resident_decoder_prover(root/tool, root/key, env=env, projection=True))
                   for r, (tool, key, _, _) in configs.items()}
        for trial, client in enumerate((7, 7, 9, 11, 13)):
            order = list(configs)
            for rank in order[trial%3:]+order[:trial%3]:
                tool, key, folder, number = configs[rank]
                data = root / folder
                public = data if rank == 5 else data / "chains"
                suffix = Path("v_proj") / f"round-{number}"
                step = Path(f"client-{client}/step-0")
                witness = data / "private" / suffix / step / "witness.json"
                statement = public / suffix / "submissions" / step / "statement.bin"
                bundle = Path(tmp) / f"{rank}-{trial}.bin"
                worker = workers[rank]
                cpu, start = cpu_seconds(worker), perf_counter()
                worker.prove(statement, witness, None, bundle)
                wall, elapsed = perf_counter()-start, cpu_seconds(worker)-cpu
                subprocess.run([root/tool, "verify-linked", root/key/"vk.bin", statement, bundle],
                               check=True, env=env, stdout=subprocess.DEVNULL)
                if trial:
                    append_csv(output, [dict(rank=rank, round=number, client=client, step=0, threads=3,
                                             cpu_s=elapsed, wall_s=wall, proof_bytes=bundle.stat().st_size,
                                             statement_bytes=statement.stat().st_size, verified=1)])


if __name__ == "__main__":
    run(*(Path(p).resolve() for p in sys.argv[1:]))
