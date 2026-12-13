"""Count one copy of each serialized upload, proof, plan and candidate, excluding private witnesses."""
import csv
from pathlib import Path
import sys

root = Path(sys.argv[1])
rows = []
for layer in ("out_proj", "v_proj"):
    for i in range(1, 9):
        d = root/layer/f"round-{i}"
        steps = [d/"submissions"/f"client-{client}"/f"step-{step}" for client in (7, 9, 11, 13) for step in (0, 1)]
        rows.append(dict(layer=layer, round=i,
            bundles=sum((s/"decoder.bin").stat().st_size for s in steps),
            statements=sum((s/"statement.bin").stat().st_size for s in steps),
            step_adapters_json=sum((s/"adapter.json").stat().st_size for s in steps),
            aggregation_proof=(d/"aggregation-proof.bin").stat().st_size,
            candidate_json=(d/"candidate.json").stat().st_size,
            metadata_json=sum((d/f).stat().st_size for f in ("plan.json", "result.json", "aggregation-plan.json"))))
writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
writer.writeheader()
writer.writerows(rows)
