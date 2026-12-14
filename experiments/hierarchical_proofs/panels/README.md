# P2.7.6.5 — two TinyStories panels and three paired seeds

The six runs use the [pilot protocol](../README.md) with a fresh shared setup. All trajectories were rerun, including original seed 27601. No pilot proof is counted. Each panel uses 768 training and 128 held-out windows from TinyStories, with no shared token-window hashes across panels. Initialization seeds repeat between panels. Within a panel both initialization and client data assignment change with the seed. This is a within-corpus replication.

The public anchor adds the panel name and seed under a new domain. The verifier uses the trusted pin for each run, the three shared verification keys and the public bundle. The anchor still comes from a trusted replay of client updates. These proofs cover hierarchical aggregation only. They do not certify local training, data provenance or NLL. The setup is experimental. The six pins must be obtained from a trusted checkout.

## Reproduce

From repository root, run the public checks with Python 3.10+ and the Go toolchain. The report reads timing samples from the recorded nodes.csv files. It rechecks all proofs and negative controls. Its fresh verification times do not replace the archived measurements.

```bash
p=experiments/hierarchical_proofs
tools=$(mktemp -d)
bash "$p/build.sh" "$tools"
python "$p/report.py" "$p/panels" "$tools"
```

To regenerate the training trajectories, keys and proofs, use the same CPU PyTorch environment as the pilot. Set ROOT to the directory containing tiny-stories-1m. Use a fresh private directory outside Git. The confirmation run combines the archived window manifest with the common model metadata.

```bash
d=$(mktemp -d)
bash "$p/panels.sh" "$ROOT" "$d"
bash "$p/build.sh" "$d" setup
bash "$p/build.sh" "$d"
bash "$p/batch.sh" "$d"
python "$p/report.py" "$d" "$d"
```

Proof generation runs sequentially by seed, original then confirmation. Each run loads a resident prover per shape. Setup and training may overlap, and both finish before proving starts. Uniform allocation is a numerical counterfactual on the same candidate sequence. Its prefix counts accepted rounds before the first rejection. No uniform proof times are inferred.

## Recorded results

[summary.csv](summary.csv) lists the six measured runs. All 480 proofs verified again from public bundles. All 60 within-run controls and 12 same-node substitutions across panels or seeds were rejected using the shared keys. Each run contains 36 rank 4 to 5 proofs, 36 rank 5 to 5 proofs and eight rank 5 to 4 proofs.

| Panel | Accepted eight-round runs | Uniform numerical prefixes | Peak units per layer | Mean final NLL |
|---|---:|---|---:|---:|
| Original | 3/3 | 0, 1, 0 | 37/64 | 1.492563 |
| Confirmation | 3/3 | 0, 5, 0 | 44/64 | 1.762997 |

The cumulative node times were 481.843003 seconds proving and 690.254 milliseconds verifying. The mean and sample standard deviation per 80-proof run were 80.31 ± 1.93 seconds and 115.04 ± 8.23 milliseconds, respectively. These are descriptive across paired runs, with no independence assumption or end-to-end latency claim. Compressed proofs totaled 78720 bytes excluding metadata, keys and encoding. The fixed budget rejected 18 of 96 feasible layer candidates in full numerical replay, including candidates after the first rejection. Adaptive-64 verified all 96.
