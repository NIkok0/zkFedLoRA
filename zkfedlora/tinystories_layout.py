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


def prepare(model_path, root):
    config = StepConfig()
    with (model_path / "TinyStoriesV2-GPT4-valid.txt").open() as source:
        story = source.read(8192).split("<|endoftext|>")[0].strip()
    for rank in (15, 5, 7, 9, 17, 31, 33):
        model, tokenizer, projections, _ = load_training_projections(
            model_path, 2, ("v_proj",), ranks={"v_proj": rank})
        proj = projections["v_proj"]
        ids = tokenizer.encode(story, add_special_tokens=False)[:9]
        if len(ids) != 9:
            raise ValueError("first story too short")
        loss, x, g = training_trace(model, proj, ids)
        base = quantize(proj.layer.weight.T, config.scale)
        adapter = Adapter(matrix(quantize(proj.a, config.scale), 64), matrix(quantize(proj.b, config.scale), rank))
        frozen = matrix(base, 64)
        result = low_rank_step(config, frozen, adapter, x, g).result
        if result != dense_step(config, frozen, adapter, x, g):
            raise ValueError("dense reference mismatch")
        folder = root / str(rank)
        folder.mkdir(parents=True, exist_ok=False, mode=0o700)
        (folder / "base.json").write_text(json.dumps(base))
        (folder / "witness.json").write_text(json.dumps(projection_witness(frozen, adapter, x, g, result)))
        context = StepContext(hashlib.sha256(MODEL_REVISION.encode()).digest(), 1, 1, 0, bytes(32))
        (folder / "context.bin").write_bytes(context.encode())
        print(rank, loss, flush=True)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
