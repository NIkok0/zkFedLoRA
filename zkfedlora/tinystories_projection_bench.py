"""Export and verify Q16 LoRA projection updates from TinyStories-1M."""

import argparse
import hashlib
import json
import os
import statistics
from pathlib import Path

from .arithmetic import StepConfig
from .decoder_bridge_bench import key_domain_cardinality
from .decoder_rank_bench import CONSTRAINTS, verify_failure
from .decoder_round_parallel_bench import sha256
from .decoder_smoke import flatten, matrix
from .layer import Adapter, dense_step, low_rank_step
from .phase5_bench import append_csv, profiled_child
from .statement import StepContext


WIDTH, RANK, POSITIONS, SAMPLES = 64, 4, 8, 6
LAYER = "transformer.h.7.attn.attention.out_proj"
MODEL_REVISION = "77f1b168e219585646439073245fe87e56b3023e"
DATA_REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
MODES = ("dense", "low-rank", "linked")


def quantize(values, scale: int) -> list[int]:
    return values.detach().mul(scale).add(0.5).floor().long().flatten().tolist()


def projection_base(projection, scale):
    """PyTorch stores the projection weights transposed relative to the circuit."""
    return matrix(quantize(projection.layer.weight.T, scale), WIDTH)


def initial_adapter(projection, scale):
    return Adapter(matrix(quantize(projection.a, scale), WIDTH),
                   matrix(quantize(projection.b, scale), RANK))


def relative_error(reference, actual) -> float:
    return (reference - actual).norm().div(reference.norm()).item()


def load_training_projection(model_path: Path, threads: int):
    model, tokenizer, projections, versions = load_training_projections(model_path, threads, ("out_proj",))
    return model, tokenizer, projections["out_proj"], versions


def load_training_projections(model_path: Path, threads: int, names, *, ranks=None):
    import torch
    from torch import nn
    from transformers import AutoModelForCausalLM, AutoTokenizer, __version__ as transformers_version

    torch.set_num_threads(threads)
    model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True, use_safetensors=False)
    if (model.config.model_type, model.config.hidden_size, model.config.num_layers) != ("gpt_neo", WIDTH, 8):
        raise RuntimeError("expected the eight-layer, width-64 TinyStories-1M model")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = model.double().eval().requires_grad_(False)
    attention = model.transformer.h[-1].attn.attention
    generator = torch.Generator().manual_seed(2026)
    scale = StepConfig().scale

    class LoRAProjection(nn.Module):
        def __init__(self, layer, rank):
            super().__init__()
            self.layer = layer
            a = torch.randn((rank, WIDTH), generator=generator, dtype=torch.float64) * 0.05
            b = torch.randn((WIDTH, rank), generator=generator, dtype=torch.float64) * 0.03
            self.a = nn.Parameter((a * scale + 0.5).floor() / scale)
            self.b = nn.Parameter((b * scale + 0.5).floor() / scale)

        def forward(self, x):
            self.input = x.detach()
            self.output = self.layer(x) + (x @ self.b) @ self.a
            if self.output.requires_grad:
                self.output.retain_grad()
            return self.output

    projections = {}
    for name in names:
        layer = getattr(attention, name)
        if (layer.in_features, layer.out_features) != (WIDTH, WIDTH):
            raise RuntimeError(f"expected a square width-{WIDTH} attention projection: {name}")
        projections[name] = LoRAProjection(layer, RANK if ranks is None else ranks[name])
        setattr(attention, name, projections[name])
    return model, tokenizer, projections, dict(torch=torch.__version__, transformers=transformers_version)


def set_projection_adapter(projection, adapter: Adapter) -> None:
    import torch

    scale = StepConfig().scale
    with torch.no_grad():
        projection.a.copy_(torch.tensor(adapter.a.rows, dtype=torch.float64) / scale)
        projection.b.copy_(torch.tensor(adapter.b.rows, dtype=torch.float64) / scale)


def training_trace(model, projection, ids: list[int], adapter: Adapter | None = None):
    import torch
    from torch.nn import functional as fs

    scale = StepConfig().scale
    if adapter is not None:
        set_projection_adapter(projection, adapter)
    inputs = torch.tensor([ids[:-1]], dtype=torch.long)
    labels = torch.tensor(ids[1:], dtype=torch.long)
    model.zero_grad(set_to_none=True)
    loss = fs.cross_entropy(model(inputs, use_cache=False).logits[0], labels)
    loss.backward()
    return (loss.item(), matrix(quantize(projection.input, scale), WIDTH),
            matrix(quantize(projection.output.grad, scale), WIDTH))


def projection_witness(base, adapter, x, g, result) -> dict:
    values = {
        "base": base, "a": adapter.a, "b": adapter.b, "x": x, "g": g,
        "y": result.values.forward, "grad_a": result.values.grad_a, "grad_b": result.values.grad_b,
        "grad_x": result.values.grad_x, "final_a": result.updated.a, "final_b": result.updated.b,
    }
    witness = {name: flatten(tensor) for name, tensor in values.items()}
    witness["salt"] = os.urandom(32).hex()
    return witness


def prepare(model_path: Path, dataset: Path, work: Path, tool: Path, env: dict[str, str]) -> dict:
    import torch

    model, tokenizer, projection, versions = load_training_projection(model_path, int(env["GOMAXPROCS"]))
    config = StepConfig()
    scale = config.scale
    base = projection_base(projection, scale)
    initial = initial_adapter(projection, scale)
    (work / "base.json").write_text(json.dumps(flatten(base)), encoding="utf-8")
    rows = []
    for source_row, story in enumerate(dataset.read_text(encoding="utf-8").split("<|endoftext|>")):
        ids = tokenizer.encode(story.strip(), add_special_tokens=False)[:POSITIONS + 1]
        if len(ids) != POSITIONS + 1:
            continue
        case = work / str(len(rows))
        case.mkdir()
        loss, x, g = training_trace(model, projection, ids)
        low = low_rank_step(config, base, initial, x, g).result
        if low != dense_step(config, base, initial, x, g):
            raise RuntimeError("dense and low-rank Q16 calculations disagree")
        witness = projection_witness(base, initial, x, g, low)
        (case / "witness.json").write_text(json.dumps(witness), encoding="utf-8")
        context = StepContext(hashlib.sha256(MODEL_REVISION.encode()).digest(), 1, len(rows) + 1, 0, bytes(32))
        (case / "context.bin").write_bytes(context.encode())
        profiled_child([str(tool), "projection-statement", str(case / "context.bin"), str(case / "witness.json"),
                        str(case / "statement.bin")], env)
        errors = {}
        for name, factor in (("a", projection.a), ("b", projection.b)):
            gradient = torch.tensor(getattr(low.values, f"grad_{name}").rows, dtype=torch.float64) / scale
            final = torch.tensor(getattr(low.updated, name).rows, dtype=torch.float64) / scale
            delta = factor.detach() - final
            errors[f"grad_{name}_relative_l2"] = relative_error(factor.grad, gradient)
            errors[f"sgd_{name}_relative_l2"] = relative_error(factor.grad * config.learning_rate_q / scale, delta)
        rows.append(dict(window=len(rows), dataset_row=source_row, next_token_loss=loss, **errors))
        if len(rows) == SAMPLES:
            break
    if len(rows) != SAMPLES:
        raise RuntimeError("validation file does not contain enough complete token windows")
    append_csv(work / "training_reference.csv", rows)
    return dict(model="roneneldan/TinyStories-1M", model_revision=MODEL_REVISION, checkpoint_sha256=sha256(model_path / "pytorch_model.bin"),
                tokenizer_sha256=sha256(model_path / "tokenizer.json"), data_revision=DATA_REVISION,
                dataset_file=dataset.name, dataset_sha256=sha256(dataset), source_dataset="roneneldan/TinyStories",
                layer=LAYER, model_layers=model.config.num_layers, vocab_size=model.config.vocab_size,
                width=WIDTH, rank=RANK, positions=POSITIONS, **versions)


def measure(tool: Path, keys: Path, work: Path, output: Path, env: dict[str, str], metadata: dict) -> None:
    output.mkdir()
    executable = str(tool)
    counts = {}
    for mode in MODES:
        stdout, _, _ = profiled_child([executable, "decoder-constraints", str(keys / mode)], env)
        match = CONSTRAINTS.search(stdout)
        if not match or int(match[1]) != RANK:
            raise RuntimeError("wrong projection key rank")
        counts[mode] = int(match[2])
    rows = {mode: [] for mode in MODES}
    for window in range(SAMPLES):
        case = work / str(window)
        offset = window % len(MODES)
        for order, mode in enumerate(MODES[offset:] + MODES[:offset], 1):
            proof = case / f"{mode}.proof"
            prove, verify = ("prove-linked", "verify-linked") if mode == "linked" else ("prove", "verify")
            keys_path = keys / mode
            _, prove_ms, _ = profiled_child([executable, prove, str(keys_path), str(case / "statement.bin"),
                                              str(case / "witness.json"), str(proof)], env)
            response, verify_ms, _ = profiled_child([executable, verify, str(keys_path / "vk.bin"),
                                                      str(case / "statement.bin"), str(proof)], env)
            if "ACCEPT " not in response:
                raise RuntimeError("external projection proof did not verify")
            row = dict(window=window, mode=mode, order=order, constraints=counts[mode],
                       fft_domain=key_domain_cardinality(keys_path / "pk.bin"), proof_bytes=proof.stat().st_size,
                       prove_cold_ms=prove_ms, verify_ms=verify_ms)
            rows[mode].append(row)
            append_csv(output / "proof_trials.csv", [row])
        print(f"Verified all three projection proofs for validation window {window}", flush=True)
    for mode, samples in rows.items():
        append_csv(output / "proof_medians.csv", [{
            **{k: samples[0][k] for k in ("mode", "constraints", "fft_domain", "proof_bytes")},
            "samples": len(samples),
            **{k: statistics.median(row[k] for row in samples) for k in ("prove_cold_ms", "verify_ms")},
        }])
    verify_failure([executable, "verify-linked", str(keys / "linked" / "vk.bin"),
                    str(work / "1" / "statement.bin"), str(work / "0" / "linked.proof")], env,
                   "invalid linked tensor opening")
    (output / "training_reference.csv").write_bytes((work / "training_reference.csv").read_bytes())
    metadata.update(gomaxprocs=int(env["GOMAXPROCS"]), executable_sha256=sha256(tool), sample_count=SAMPLES,
                    vk_sha256={mode: sha256(keys / mode / "vk.bin") for mode in MODES})
    (output / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def main(args: argparse.Namespace) -> None:
    env = {**os.environ, "GOMAXPROCS": str(args.threads)}
    paths = {name: getattr(args, name).resolve() for name in ("tool", "model", "dataset", "work", "keys", "output")}
    paths["work"].mkdir()
    meta = prepare(paths["model"], paths["dataset"], paths["work"], paths["tool"], env)
    paths["keys"].mkdir()
    for mode in MODES:
        profiled_child([str(paths["tool"]), "setup-projection", str(paths["keys"] / mode), mode,
                        str(paths["work"] / "base.json")], env)
    measure(paths["tool"], paths["keys"], paths["work"], paths["output"], env, meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tool", "model", "dataset", "work", "keys", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    main(parser.parse_args())
