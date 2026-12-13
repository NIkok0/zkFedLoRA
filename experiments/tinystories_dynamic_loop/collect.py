"""Cross-check published measurements. Cryptographic replay requires the private archive."""
import csv
import json
from pathlib import Path
import sys
from statistics import mean


def collect(folder):
    def rows(file):
        with (folder/file).open() as f:
            result = list(csv.DictReader(f))
        if [int(r["round"]) for r in result] != list(range(1, 9)):
            raise ValueError("incomplete chain")
        return result

    modes = ("fixed4", "fixed8", "dynamic", "zk")
    data = {mode: rows(mode+".csv") for mode in modes}
    proofs = rows("proofs.csv")
    pins = json.loads((folder/"pins.json").read_text())
    threshold = (4*65536**2)**2//500**2
    if len({r["initial_nll"] for group in data.values() for r in group}) != 1:
        raise ValueError("initial loss differs")
    for mode, group in data.items():
        previous = None
        for r in group:
            a, b = int(r["input_rank"]), int(r["output_rank"])
            if (r["mode"] != mode or int(r["seed"]) != 20261214 or int(r["threshold"]) != threshold
                    or int(r["adapter_bytes"]) != 2048*(8+a+b)
                    or int(r["both_pass"]) != (max(int(r["out_sse"]), int(r["v_sse"])) <= threshold)
                    or (previous and (previous["end"] != r["start"] or previous["output_rank"] != r["input_rank"]))):
                raise ValueError("inconsistent chain")
            previous = r
    for r, ref, p in zip(data["zk"], data["dynamic"], proofs, strict=True):
        if r != dict(ref, mode="zk"):
            raise ValueError("proof changed training trajectory")
        label = r["input_rank"]+"-"+r["output_rank"]
        if (any(r[k] != p[k] for k in ("input_rank", "output_rank", "threshold"))
                or not int(r["v_sse"]) <= threshold < int(p["lower"]) or r["both_pass"] != "1"
                or p["vk_sha256"] != pins[label] or int(p["proof_bytes"]) <= 0
                or int(p["gram_control_rejected"]) != (r["round"] == "2")):
            raise ValueError("invalid certificate measurements")
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["mode", "final_nll", "within_budget_rounds", "adapter_bytes", "new_v_proof_bytes",
                  "mean_v_prove_ms", "mean_v_verify_and_advance_ms"])
    for mode, group in data.items():
        extra = [sum(int(p["proof_bytes"]) for p in proofs),
                 *[round(mean(float(p[k]) for p in proofs), 2) for k in ("prove_ms", "verify_advance_ms")]]
        out.writerow([mode, group[-1]["heldout_nll"], sum(int(r["both_pass"]) for r in group),
                      sum(int(r["adapter_bytes"]) for r in group), *(extra if mode == "zk" else [0, "", ""])])


if __name__ == "__main__":
    collect(Path(sys.argv[1]))
