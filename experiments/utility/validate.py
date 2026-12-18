"""Independent small-panel checks for the FP64 fast scoring path."""
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from run import (SOURCE, LAYERS, SPLIT, RANK, joint_inputs, joint_initial, joint_terminals,
                 aggregate, product, hidden, reference, effects, covariance, candidates)
from zkfedlora.tinystories_joint_projection import set_joint


def validate(root):
    path = root / 'tiny-stories-1m'
    model, proj, bases, draws, held, _ = joint_inputs(
        path, path / 'TinyStoriesV2-GPT4-valid.txt', SOURCE, 1)
    seed = min(draws)
    clients = joint_terminals(model, proj, bases, joint_initial(seed), draws[seed], 1)
    exact = {k: np.mean(list(map(product, xs)), axis=0) for k, xs in clients.items()}
    idx = np.random.default_rng(SPLIT).permutation(len(held))
    ids = torch.tensor(np.asarray(held)[idx[64:68]], dtype=torch.long)
    with torch.inference_mode():
        adapters = {k: aggregate('factor', xs)[0] for k, xs in clients.items()}
        set_joint(proj, adapters)
        native = model(ids[:, :-1], use_cache=False).logits.flatten(0, 1)
        dense = model.lm_head(hidden(model, proj, {k: product(a) for k, a in adapters.items()}, ids))
        torch.testing.assert_close(native, dense, rtol=1e-10, atol=1e-10)
        h = hidden(model, proj, exact, ids)
        x = {k: p.input.flatten(0, 1).numpy() for k, p in proj.items()}
        ref = reference(model, h, ids)
        logits = model.lm_head(h)
        labels = ids[:, 1:].flatten()
        baseline = cross_entropy(logits, labels).item()
        np.testing.assert_allclose(ref[2], baseline, rtol=0, atol=1e-12)
        logp = logits.log_softmax(-1)
        for layer in LAYERS:
            cov = covariance(x[layer])
            for name, w in candidates(exact[layer], clients[layer], cov, np.random.default_rng(42)):
                if np.linalg.matrix_rank(w, tol=1e-12) > RANK:
                    raise ValueError(name)
                e = w - exact[layer]
                np.testing.assert_allclose((e * (cov['activation'] @ e)).sum(),
                                           np.sum((x[layer] @ e)**2)/len(x[layer]), rtol=1e-10)
                alt = hidden(model, proj, {**exact, layer:w}, ids)
                kl, delta = effects(model, alt - h, ref)
                direct = model.lm_head(alt)
                truth = (logp.exp() * (logp - direct.log_softmax(-1))).sum(1).mean().item()
                np.testing.assert_allclose([kl, delta], [truth, cross_entropy(direct, labels).item()-baseline],
                                           rtol=0, atol=1e-12)
    print('PASS: factor logits, rank, activation error and direct KL/NLL on 28 candidates')


if __name__ == '__main__':
    validate(Path(sys.argv[1]))
