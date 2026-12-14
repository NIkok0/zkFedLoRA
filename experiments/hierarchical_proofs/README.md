# P2.7.6.4 — TinyStories-1M offline aggregation proof replay

This pilot uses the first original-panel seed (27601) of [the numerical study](../hierarchical_loop/README.md). The trusted preparer reruns eight rounds and checks the archived input and state hashes, NLL, exact SSE and five node SSEs for both projections. It computes Poseidon adapter commitments from the matched factors. Client positions 1–16 follow the four draw IDs in order and local IDs 7, 9, 11, 13 within each draw.

Each layer has four unit-weight groups of four and one root with four weights of four. Intermediates have rank 5. The outputs have ranks 4 (out_proj) and 5 (v_proj). Each BN254 Groth16 proof uses the packed Gram circuit, with four inputs. The build overlay permits rank 5 to 4 in this experiment only. Adaptive-64 allocates integer radius units per node. For each layer the verifier checks that the sum is at most 64. Each proof bounds its squared residual by the square of its allocated radius. The triangle inequality then bounds the total residual by the original tolerance. This does not certify SVD optimality or minimum rank.

The pinned SHA-256 digest authenticates a trusted replay anchor containing the ordered terminal and final commitments, round states, draw IDs and verification-key hashes. The verifier regenerates all plans, checks state continuity and binds node identity, prior history and current allocation into each public statement. The resulting tip identifies the statement history. Proofs are independent and checked individually. This is offline replay, with the entire anchor available before proving. It trusts the anchor producer, local training and experimental setups. No proof links an SGD computation to its terminal commitment. Allocation bins and commitments are public.

## Public verification

From repository root, with Go dependencies and Python 3.10+ available, run the following. The pin must come from a trusted checkout independently of any supplied bundle. No model, training data, private factors, setup or proving key is required.

```bash
p=experiments/hierarchical_proofs
d=$(mktemp -d)
bash "$p/build.sh" "$d"
python "$p/chain.py" "$d" "$p/bundle.json" "$(cat "$p/pin")"
python "$p/audit.py" "$d" "$p"
```

## Full rerun

Use the same CPU PyTorch environment and model directory as the numerical study. The second argument must be a new private directory outside the repository. Setup and proving are randomized, so a rerun produces a different pin and proofs.

```bash
bash experiments/hierarchical_proofs/run.sh "$ROOT" "$PRIVATE/new-pilot"
```

The resident prover loads each shape once. Per-node microseconds in nodes.csv include local plan and witness reads and proof serialization for proving, and plan reconstruction from file, proof reading and pairing checks for verification. They exclude training, setup, key loading, Python orchestration and process startup. Timings are one sample per node, with GOMAXPROCS=8. The 164-byte compressed size excludes public inputs, keys and JSON framing.

## Recorded run

All 80 proofs passed independent public verification. All 10 negative controls in audit.py were rejected, including a separate round-two check after changing only the round-one budget. The 16 layer allocations used 15 to 37 units out of 64. Uniform allocation in the numerical reference would stop on round one (out_proj). Its round-five out_proj failure is a counterfactual diagnostic. No uniform-allocation proofs were timed.

| Input to output rank | Constraints per node | Nodes | Proving time (s) | Verification time (ms) |
|---|---:|---:|---:|---:|
| 4 to 5 | 197286 | 36 | 35.244571 | 47.585 |
| 5 to 5 | 239957 | 36 | 36.294683 | 48.532 |
| 5 to 4 | 229096 | 8 | 8.364315 | 11.051 |
| Total | | 80 | 79.903569 | 107.168 |

Compressed proofs total 13120 bytes. The public JSON bundle is 46155 bytes. The final statement history digest is `a7c80509427888476111f5dce369a58eb3df298d90a480c6d6628b92791a6188`.
