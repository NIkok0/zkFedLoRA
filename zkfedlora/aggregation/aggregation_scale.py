"""Measure compiled BN254 constraint counts, not time to generate proofs."""
import csv
import os
import re
import subprocess
from pathlib import Path
from time import monotonic


PROOF = Path(__file__).resolve().parents[2]/"proof"
TAGS = ("zkfed_width{width},zkfed_rank{rank},zkfed_packed_statement,zkfed_reuse_statement,"
        "zkfed_sequence8,zkfed_pack_bridge_trace,zkfed_bridge_sponge")


def build(go, root):
    root.mkdir(exist_ok=True)
    for width in (64, 128, 256, 512):
        for rank in (4, 8):
            for prefix in ("w", "sym"):
                tags = TAGS.format(width=width, rank=rank)
                if prefix == "sym":
                    tags += ",zkfed_symmetric"
                subprocess.run([go, "build", "-buildvcs=false", "-tags", tags, "-o",
                                root/f"{prefix}{width}-r{rank}", "."], cwd=PROOF, check=True)


def profile(binary, width, rank, mode):
    args = (["profile-minimum-rank"] if mode == "minimum" else
            ["profile-aggregation-constraints", mode, "4", str(rank+1)])
    start = monotonic()
    report = subprocess.check_output([binary, *args], text=True,
                                      env=dict(os.environ, GOMAXPROCS="5", GOMEMLIMIT="6500MiB"))
    count = int(re.search(r"\bcount=(\d+)", report)[1])
    return dict(width=width, rank=rank, mode=mode, constraints=count,
                compile_wall_s=round(monotonic()-start, 3))


def run(root, output):
    with output.open("x", newline="") as stream:
        writer = None
        for width in (64, 128, 256, 512):
            for rank in (4, 8):
                for mode in ("low-rank", "minimum", "dense"):
                    row = profile(root/f"w{width}-r{rank}", width, rank, mode)
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(row), lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
                    stream.flush()
                    print(row, flush=True)


def symmetric(root, output):
    with output.open("x", newline="") as stream:
        writer = None
        for width in (64,128,256,512):
            for rank in (4,8):
                row = profile(root/f"sym{width}-r{rank}", width, rank, "minimum")
                row["mode"] = "symmetric"
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()


def crossover(go, root, output):
    """Measure adjacent sizes with an isolated Go overlay, leaving production tags intact."""
    import json
    from tempfile import TemporaryDirectory
    proof = PROOF
    source = proof/"internal/layout/width_sixty_four.go"
    tags = TAGS.format(width=64, rank=8)
    with TemporaryDirectory() as tmp, output.open("x", newline="") as stream:
        overlay = Path(tmp)/"overlay.json"
        replacement = Path(tmp)/"width.go"
        overlay.write_text(json.dumps({"Replace": {str(source): str(replacement)}}))
        writer = None
        for width in (79, 80, 81, 82):
            replacement.write_text(source.read_text().replace("= 64", f"= {width}"))
            for sym in (False, True):
                binary = root/f"cross{width}-{sym}"
                subprocess.run([go, "build", "-buildvcs=false", "-overlay", overlay, "-tags",
                                tags+(",zkfed_symmetric" if sym else ""), "-o", binary, "."], cwd=proof, check=True)
                for mode in (["minimum"] if sym else ["dense", "minimum"]):
                    row = profile(binary, width, 8, mode)
                    if sym:
                        row["mode"] = "symmetric"
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(row), lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
                    stream.flush()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--go", default="go")
    args = parser.parse_args()
    args.root = args.root.resolve()
    args.output.mkdir()
    build(args.go, args.root)
    run(args.root, args.output/"counts.csv")
    symmetric(args.root, args.output/"symmetric.csv")
    crossover(args.go, args.root, args.output/"crossover.csv")
