"""Train rank-4 adapters jointly on the final GPT-Neo value and output projections."""

import argparse
import math
from collections import defaultdict

from .aggregation_error_bench import CONFIG
from .arithmetic import Matrix
from .decoder_round_parallel_bench import sha256
from .decoder_round_smoke import write_json
from .decoder_smoke import matrix
from .layer import Adapter, dense_step, low_rank_step
from .phase5_bench import append_csv
from .tinystories_aggregation_loop import CLIENTS, DENOMINATOR, HELDOUT, RANK, STEPS, THRESHOLD, WIDTH, evaluate_windows
from .tinystories_alignment_long_horizon import MODES, ROUNDS, csv_rows, digest_window, late_round_stability
from .tinystories_alignment_replication import INITIAL_SEEDS, aggregate, initial_adapter, summarize
from .tinystories_federated_bench import read_json
from .tinystories_projection_bench import POSITIONS, load_training_projections, projection_base, quantize, set_projection_adapter


LAYERS = ("out_proj", "v_proj")
AUDIT_ROUNDS = 2


def joint_inputs(model_path, dataset, source, threads, *, ranks=None):
    previous = read_json(source / "environment.json")
    for key, path in (("dataset_sha256", dataset), ("checkpoint_sha256", model_path / "pytorch_model.bin"),
                      ("tokenizer_sha256", model_path / "tokenizer.json")):
        if previous[key] != sha256(path):
            raise RuntimeError(f"joint experiment input differs from the long-horizon experiment: {key}")
    model, tokenizer, projections, versions = load_training_projections(model_path, threads, LAYERS, ranks=ranks)
    bases = {name: projection_base(projection, CONFIG.scale)
             for name, projection in projections.items()}
    manifest = source / "data_windows.csv"
    stories = dataset.read_text(encoding="utf-8").split("<|endoftext|>")
    windows, heldout, seen = defaultdict(dict), {}, set()
    for row in csv_rows(manifest):
        text = stories[int(row["dataset_row"])].strip()
        ids = tuple(tokenizer.encode(text, add_special_tokens=False)[:POSITIONS+1])
        if len(ids) != POSITIONS+1 or ids in seen or digest_window(ids) != row["window_sha256"]:
            raise RuntimeError("joint experiment could not reproduce the window manifest")
        seen.add(ids)
        slot = int(row["slot"])
        slots = heldout if row["split"] == "heldout" else windows[int(row["seed"]), int(row["client"])]
        if slot in slots:
            raise RuntimeError("duplicate training or held-out slot")
        slots[slot] = ids
    if (set(heldout) != set(range(HELDOUT)) or
            set(windows) != {(seed, client) for seed in INITIAL_SEEDS for client in CLIENTS} or
            any(set(slots) != set(range(ROUNDS*STEPS)) for slots in windows.values())):
        raise RuntimeError("unexpected joint data schedule")
    draws = {seed: {client: [windows[seed, client][slot] for slot in range(ROUNDS*STEPS)]
                    for client in CLIENTS} for seed in INITIAL_SEEDS}
    metadata = {**previous, **versions, "projection_paths": [f"transformer.h.7.attn.attention.{name}" for name in LAYERS],
                "source_windows_sha256": sha256(manifest), "audit_rounds": AUDIT_ROUNDS,
                "initialization": "out projection uses the original seed, value projection uses seed+1000003"}
    return model, projections, bases, draws, [heldout[i] for i in range(HELDOUT)], metadata


def joint_initial(seed, projections=None):
    seeds = dict(zip(LAYERS, (seed, seed + 1000003), strict=True))
    result = {}
    for name, layer_seed in seeds.items():
        adapter = initial_adapter(layer_seed)
        rank = RANK if projections is None else projections[name].a.shape[0]
        if rank == 2*RANK:
            extra = initial_adapter(layer_seed + 2000003)
            adapter = Adapter(Matrix(adapter.a.rows + extra.a.rows),
                              Matrix(tuple(row + (0,)*RANK for row in adapter.b.rows)))
        elif rank != RANK:
            raise ValueError(f"joint initialization supports rank {RANK} or {2*RANK}")
        result[name] = adapter
    return result


def set_joint(projections, adapters):
    for name, projection in projections.items():
        set_projection_adapter(projection, adapters[name])


def joint_nll(model, projections, adapters, heldout):
    set_joint(projections, adapters)
    return float(evaluate_windows(model, heldout).mean())


def joint_terminals(model, projections, bases, adapter, train, number, observe=None, *, participants=CLIENTS):
    import torch
    from torch.nn import functional as fs

    terminals = {name: [] for name in LAYERS}
    for client in participants:
        start = adapter
        for step, ids in enumerate(train[client][(number-1)*STEPS:number*STEPS]):
            set_joint(projections, start)
            model.zero_grad(set_to_none=True)
            inputs = torch.tensor([ids[:-1]], dtype=torch.long)
            labels = torch.tensor(ids[1:], dtype=torch.long)
            loss = fs.cross_entropy(model(inputs, use_cache=False).logits[0], labels)
            loss.backward()
            updated = {}
            for name, projection in projections.items():
                x = matrix(quantize(projection.input, CONFIG.scale), WIDTH)
                g = matrix(quantize(projection.output.grad, CONFIG.scale), WIDTH)
                result = low_rank_step(CONFIG, bases[name], start[name], x, g).result
                if observe:
                    if result != dense_step(CONFIG, bases[name], start[name], x, g):
                        raise RuntimeError("Dense/low-rank arithmetic disagreement during joint training")
                    observe(name, client, step, loss.item(), start[name], x, g, result)
                updated[name] = result.updated
            start = updated
        for name in LAYERS:
            terminals[name].append(start[name])
    return terminals


def simulate(model, projections, bases, seed, train, heldout, *, modes=MODES, rounds=ROUNDS, diagnose=None, reference_mode="aligned"):
    initial = joint_initial(seed, projections)
    initial_nll = joint_nll(model, projections, initial, heldout)
    starts = dict.fromkeys(modes, initial)
    results, reference = [], []
    for number in range(1, rounds+1):
        shared = joint_terminals(model, projections, bases, initial, train, number) if number == 1 else None
        for mode, start in starts.items():
            terminals = shared if shared is not None else joint_terminals(model, projections, bases, start, train, number)
            choices = {name: aggregate(mode, terminals[name]) for name in LAYERS}
            starts[mode] = {name: choices[name][0] for name in LAYERS}
            nll = joint_nll(model, projections, starts[mode], heldout)
            maximum = max(value[1] for value in choices.values())
            row = dict(seed=seed, round=number, variant=mode, heldout_nll=nll, initial_nll=initial_nll,
                       aggregate_frobenius_error=math.sqrt(maximum)/DENOMINATOR, within_original_bound=int(maximum<=THRESHOLD),
                       delta_nll_vs_initial=nll-initial_nll)
            for name, (_, squared, drift) in choices.items():
                row[f"{name}_squared_residual"] = squared
                row[f"{name}_pre_q16_coordinate_drift"] = drift
            if diagnose:
                diagnose(row, terminals)
            results.append(row)
            if mode == reference_mode:
                reference.append((terminals, starts[mode], nll, choices))
    return results, reference


def run_numeric(args):
    args.output.mkdir()
    model, projections, bases, draws, heldout, metadata = joint_inputs(args.model, args.dataset, args.source, args.threads)
    rows, eligible = [], []
    for seed, train in draws.items():
        result, _ = simulate(model, projections, bases, seed, train, heldout)
        append_csv(args.output / "per_split.csv", result)
        rows.extend(result)
        if all(row["within_original_bound"] for row in result if row["variant"] == "aligned" and row["round"] <= AUDIT_ROUNDS):
            eligible.append(seed)
        print(f"Seed {seed}: " + ", ".join(f"{r['variant']}={r['heldout_nll']:.8f}" for r in result[-len(MODES):]), flush=True)
    summarize(rows, args.output, rounds=ROUNDS, modes=MODES)
    late_round_stability(rows, args.output)
    for key in ("layer", "audit_seed", "reused_proof_rounds", "executable_sha256", "local_vk_sha256",
                "gram_vk_sha256", "audit_selection", "prefix_cases_reproduced", "original_audit_seed", "proof_workers", "gomaxprocs"):
        metadata.pop(key, None)
    write_json(args.output / "environment.json", {
        **metadata, "audit_seed": min(eligible, default=None),
        "audit_selection": "first original seed with both projections in bound for both proof rounds",
        "numeric_threads": args.threads, "single_loss_backward_for_both_projections": True,
        "frobenius_summary": "maximum of the two separately evaluated projection residuals",
    })


if __name__ == "__main__":
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("model", "dataset", "source", "output"):
        parser.add_argument(f"--{flag}", type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument("--threads", type=int, default=4)
    run_numeric(parser.parse_args())
