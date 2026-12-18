"""Generate one independent Q16 v_proj step per rank on the same TinyStories window."""
import hashlib
import json
import sys
from pathlib import Path

from .arithmetic import StepConfig
from .decoder_smoke import matrix
from .layer import Adapter, dense_step, low_rank_step
from .statement import StepContext
from .tinystories_projection_bench import (
    MODEL_REVISION, load_training_projections, projection_witness, quantize, training_trace,
)


def prepare(model_path, root, *, sweep=False):
    config = StepConfig()
    with (model_path / "TinyStoriesV2-GPT4-valid.txt").open() as source:
        stories = source.read(65536).split("<|endoftext|>")
    lengths = (4, 8, 16, 32, 64) if sweep else (8,)
    for rank in ((5, 9, 15, 17, 31, 33) if sweep else (15, 5, 7, 9, 17, 31, 33)):
        model, tokenizer, projections, _ = load_training_projections(
            model_path, 2, ("v_proj",), ranks={"v_proj": rank})
        proj = projections["v_proj"]
        for story in stories:
            ids = tokenizer.encode(story.strip(), add_special_tokens=False)[:max(lengths) + 1]
            if len(ids) == max(lengths) + 1:
                break
        else:
            raise ValueError("no story covers the requested window")
        for length in lengths:
            loss, x, g = training_trace(model, proj, ids[:length + 1])
            base = quantize(proj.layer.weight.T, config.scale)
            adapter = Adapter(matrix(quantize(proj.a, config.scale), 64), matrix(quantize(proj.b, config.scale), rank))
            frozen = matrix(base, 64)
            result = low_rank_step(config, frozen, adapter, x, g).result
            if result != dense_step(config, frozen, adapter, x, g):
                raise ValueError("dense reference mismatch")
            folder = (root / str(length) if sweep else root) / str(rank)
            folder.mkdir(parents=True, exist_ok=False, mode=0o700)
            (folder / "base.json").write_text(json.dumps(base))
            (folder / "witness.json").write_text(json.dumps(projection_witness(frozen, adapter, x, g, result)))
            context = StepContext(hashlib.sha256(MODEL_REVISION.encode()).digest(), 1, 1, 0, bytes(32))
            (folder / "context.bin").write_bytes(context.encode())
            print(f"{length},{rank},{loss}" if sweep else f"{rank} {loss}", flush=True)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]), sweep="--sweep" in sys.argv[3:])
