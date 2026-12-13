"""Verify archived linked samples and distinguish wire measurements from estimates."""
import csv
import re
import subprocess
import sys
from pathlib import Path


def verify(directory):
    statement = directory / "statement.bin"
    proof = directory / "proof.bin"
    command = [directory / "tool", "verify-linked", directory / "keys/vk.bin", statement]
    result = subprocess.check_output([*command, proof], text=True)
    m = re.search(r"ACCEPT LINKED (\w+) \(matrix=(\d+) bytes, arithmetic=(\d+) bytes, bundle=(\d+) bytes\)", result)
    if not m or int(m[4]) != proof.stat().st_size:
        raise ValueError("unexpected linked proof")
    data = proof.read_bytes()
    header = len(data) - int(m[2]) - int(m[3])
    # Swap two valid commitments, alter the sumcheck frame and corrupt the Q16 proof.
    swapped = data[:4] + data[36:68] + data[4:36] + data[68:]
    path = directory / "negative.bin"
    try:
        for index, expected in [(None, "invalid linked tensor opening"),
                                (header, "invalid LoRA matrix proof"), (-1, "invalid linked Q16 proof")]:
            blob = bytearray(swapped if index is None else data)
            if index is not None:
                blob[index] ^= 1
            path.write_bytes(blob)
            failure = subprocess.run([*command, path], capture_output=True, text=True)
            if failure.returncode <= 0 or expected not in failure.stdout + failure.stderr:
                raise ValueError(f"missing rejection {expected}")
    finally:
        path.unlink(missing_ok=True)
    return int(m[2]), header, len(data)


def collect(root, log):
    text = log.read_text()
    if "--- PASS: TestLayoutSweep" not in text or "FAIL" in text:
        raise ValueError("incomplete sweep")
    best = dict(re.findall(r"BEST (\d+),\[([\d ]+)\]", text))
    rows = re.findall(r"SIZE (\d+),\[([\d ]+)\],(\d+),(\d+),(\d+)", text.split("--- PASS: TestLayoutSweep")[0])
    if len(rows) != 18 or len(best) != 7:
        raise ValueError("incomplete layouts")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["rank", "blocks", "selected", "matrix_bytes_measured", "matrix_verified",
                     "dense_equal", "header_bytes_formula", "bundle_bytes_formula", "bundle_bytes_verified",
                     "negative_checks_passed"])
    for rank, blocks, matrix, header, total in rows:
        selected = blocks == best[rank]
        linked = selected and rank in {"15", "33"}
        if linked and verify(root / rank) != (int(matrix), int(header), int(total)):
            raise ValueError("linked proof size mismatch")
        writer.writerow([rank, blocks.replace(" ", "+"), int(selected), matrix, 1, 1, header,
                         total, total if linked else "", 3 if linked else ""])


if __name__ == "__main__":
    collect(Path(sys.argv[1]), Path(sys.argv[2]))
