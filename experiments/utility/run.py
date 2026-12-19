"""P3.1 paired single-projection evaluation on the existing TinyStories draws."""
import argparse
import csv
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from zkfedlora.tinystories_joint_projection import (
    LAYERS, RANK, aggregate, joint_initial, joint_inputs, joint_terminals,
)
from zkfedlora.tinystories_factor_alignment import float_factors
from zkfedlora.tinystories_aggregation_loop import CONFIG, DENOMINATOR, THRESHOLD

SOURCE = Path(__file__).resolve().parents[1] / "results/tinystories_alignment_long_horizon"
SPLIT = 31001
K = 8


def product(adapter):
    b, a = float_factors(adapter)
    return b @ a


def covariance(x):
    c = x.T @ x / len(x)
    values, q = np.linalg.eigh(c)
    # Trace preserving isotropic tail, top K modes kept exactly.
    lam = values[:-K].mean()
    low = lam * np.eye(len(c)) + (q[:, -K:] * (values[-K:] - lam)) @ q[:, -K:].T
    return {"activation": c, "diagonal": np.diag(c.diagonal()), "low8": low}


def weighted_factors(target, c):
    # Ridge regularization only for fitting. Score using the original C.
    l = np.linalg.cholesky(c + 1e-6 * np.trace(c) / len(c) * np.eye(len(c)))
    u, s, vh = np.linalg.svd(l.T @ target, full_matrices=False)
    scale = np.sqrt(s[:RANK])
    b = np.linalg.solve(l.T, u[:, :RANK] * scale)
    a = scale[:, None] * vh[:RANK]
    return b, a


def weighted(target, c):
    b, a = weighted_factors(target, c)

    def q(x):
        return np.floor(x * CONFIG.scale + 0.5) / CONFIG.scale
    return q(b) @ q(a)


def candidates(target, terminals, covs, rng):
    for method in ("factor", "balanced", "aligned"):
        yield method, product(aggregate(method, terminals)[0])
    for name, c in covs.items():
        yield "fit_" + name, weighted(target, c)
    # Continuous controls stay rank <= RANK. Perturb within the right
    # singular subspace, orthogonal to the discarded residual.
    _, _, vh = np.linalg.svd(target, full_matrices=False)
    v = vh[:RANK]
    best = (target @ v.T) @ v
    radius = np.linalg.norm(target - product(aggregate("factor", terminals)[0]))
    delta = np.sqrt(max(0, radius**2 - np.linalg.norm(target - best)**2))
    for j in range(8):
        d = rng.normal(size=(len(target), RANK))
        yield f"random_{j}", best + (d * (delta / np.linalg.norm(d))) @ v


@torch.inference_mode()
def hidden(model, projections, weights, ids):
    # Install exact dense products temporarily, including the rank-unrestricted
    # reference. No modification survives a forward pass.
    hooks = []
    try:
        for name, layer in projections.items():
            w = torch.from_numpy(weights[name])
            def replace(module, inputs, output, w=w):
                return module.layer(inputs[0]) + inputs[0] @ w
            hooks.append(layer.register_forward_hook(replace))
        return model.transformer(ids[:, :-1], use_cache=False).last_hidden_state.flatten(0, 1)
    finally:
        for hook in hooks:
            hook.remove()


@torch.inference_mode()
def reference(model, h, ids):
    logits = model.lm_head(h)
    logp = logits.log_softmax(-1)
    labels = ids[:, 1:].reshape(-1, 1)
    return logp.exp_(), labels, -logits.gather(1, labels).mean().item() + logits.logsumexp(1).mean().item()


@torch.inference_mode()
def effects(model, change, ref):
    # KL(p||q) = log E_p exp(delta) - E_p delta. Center before expm1
    # to avoid subtracting two large log-softmax values for tiny changes.
    p, labels, base = ref
    d = model.lm_head(change)
    d.sub_((p * d).sum(1, keepdim=True))
    label = d.gather(1, labels)
    mean = (p * d).sum(1)
    normalizer = (p * d.expm1_()).sum(1).log1p_()
    kl = (normalizer - mean).mean().item()
    return kl, normalizer.mean().item() - label.mean().item()


def run(root, output, seeds=12, rounds=2):
    output.mkdir()
    path = root / "tiny-stories-1m"
    model, proj, bases, draws, held, meta = joint_inputs(
        path, path / "TinyStoriesV2-GPT4-valid.txt", SOURCE, 1)
    assert model.lm_head.bias is None
    idx = np.random.default_rng(SPLIT).permutation(len(held))
    cal, test = torch.tensor(np.asarray(held)[idx], dtype=torch.long).chunk(2)
    config = dict(seeds=sorted(draws)[:seeds], rounds=rounds, calibration_slots=idx[:len(cal)].tolist(),
                  test_slots=idx[len(cal):].tolist(), torch=torch.__version__, numpy=np.__version__,
                  transformers=meta["transformers"], manifest=meta["source_windows_sha256"],
                  checkpoint=meta["checkpoint_sha256"], dataset=meta["dataset_sha256"])
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    start = monotonic()
    with (output / "observations.csv").open("x", newline="") as f:
        writer = None
        for seed in config["seeds"]:
            state = joint_initial(seed)
            for number in range(1, rounds + 1):
                clients = joint_terminals(model, proj, bases, state, draws[seed], number)
                exact = {k: np.mean(list(map(product, xs)), axis=0) for k, xs in clients.items()}
                hidden(model, proj, exact, cal)
                stats = {k: covariance(p.input.flatten(0, 1).numpy()) for k, p in proj.items()}
                h = hidden(model, proj, exact, test)
                ref = reference(model, h, test)
                for i, layer in enumerate(LAYERS):
                    rng = np.random.default_rng([SPLIT, seed, number, i])
                    for method, w in candidates(exact[layer], clients[layer], stats[layer], rng):
                        e = w - exact[layer]
                        metrics = {k: float((e * (c @ e)).sum()) for k, c in stats[layer].items()}
                        candidate = hidden(model, proj, {**exact, layer:w}, test)
                        kl, delta = effects(model, candidate - h, ref)
                        norm = np.linalg.norm(e)
                        row = dict(seed=seed, round=number, layer=layer, method=method,
                                   frobenius=norm, **metrics, kl=kl, delta_nll=delta,
                                   abs_delta_nll=abs(delta), exact_nll=ref[2], nll=ref[2]+delta,
                                   ppl=np.exp(ref[2]+delta), within_bound=int((norm*DENOMINATOR)**2 <= THRESHOLD))
                        if not np.isfinite(list(row.values())[4:]).all() or kl < -1e-15:
                            raise ArithmeticError(row)
                        if writer is None:
                            writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                            writer.writeheader()
                        writer.writerow(row)
                    f.flush()
                    print(seed, number, layer, round(monotonic()-start, 2), flush=True)
                del ref
                state = {k: aggregate("factor", xs)[0] for k, xs in clients.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.root, args.output)
