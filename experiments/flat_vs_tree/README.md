# P2.8.1 — Flat and hierarchical certificates on identical updates

## Paired design

The unit is a projection in one round of a [P2.7.6.5 trajectory](../hierarchical_proofs/panels/README.md). The 96 pairs cover six trajectories, eight rounds and two projections. Each has the same 16 ordered Q16 input adapters, unit client weights, final adapter and global squared-residual threshold floor((16 × 65536²)² / 500²). Replay checks all 1632 adapter commitments against the trusted tree anchors. A Flat proof certifies the **same hierarchical output** directly. This experiment measures the cost of certification, without changing the training algorithm or comparing independent SVD outputs.

The selector chooses Dense for the 16-input direct circuit and Gram for each four-input tree node. Both use packed BN254 Groth16 at width 64. A tree proves four group residuals and a root residual with group weights four. Adaptive-64 and the triangle inequality imply the global bound. Direct certification needs no intermediate commitments or allocation. The two relations have different witnesses and acceptance conditions. Direct certification alone does not establish any intermediate group statement.

| Input to final rank | Layer pairs | Flat constraints | Tree constraints summed | Tree largest node |
|---|---:|---:|---:|---:|
| 4 to 4 | 48 | 824864 | 1018240 | 229096 |
| 4 to 5 | 6 | 836596 | 1029101 | 239957 |
| 5 to 5 | 42 | 1024308 | 1199785 | 239957 |

The full comparison uses archived tree node timings and fresh Flat timings in separate sessions with GOMAXPROCS=8. Pairing controls data and outputs, not host load. A second tree run for original seed 27601 on the Flat host checks timing sensitivity and supplies memory observations. It is excluded from the 96 pairs. Both modes use one resident process per shape, sequential execution, no concurrent proving and no warm-up discard. Timings include per-node file operations and exclude training, setup, key loading, process startup and Python orchestration. RSS reports the process high-water mark including key loading. Batch lengths differ. Proof bytes exclude keys, public statements and framing. No distributed latency is measured.

## Public checks

Run from the repository root with the Go dependencies and Python 3.10+. Trust the pins from an authenticated checkout. The public verifier rebuilds statements from the archived anchors, checks the key pin, verifies 96 Flat proofs and 480 tree proofs, and rejects three same-shape substitutions. Timing records are observations, not authenticated by the proofs. The anchor producer, training and experimental setups remain trusted.

```bash
p=experiments/hierarchical_proofs
f=experiments/flat_vs_tree
tools=$(mktemp -d)
bash "$p/build.sh" "$tools"
export PYTHONPATH="$PWD/$p:$PWD/experiments/hierarchical:$PWD"
python "$f/compare.py" "$tools" "$f/results"
python "$p/chain.py" "$tools" "$f/results/control_bundle.json" "$(cat "$f/results/control_pin")"
```

## Fresh measurement

Use the pilot CPU training environment and model root. Keep private work outside Git. Setup and training may overlap but must finish before measurement. Randomized setup produces fresh keys and pins.

```bash
d=$(mktemp -d)
export GOMAXPROCS=8 HIERARCHY_RSS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
bash "$p/panels.sh" "$ROOT" "$d"
bash "$f/setup.sh" "$d"
bash "$f/control.sh" "$d" setup
python "$f/flat.py" "$d"
bash "$f/control.sh" "$d" run
python "$f/collect.py" "$d" "$d/results"
```

## Observed results

[Paired timings](results/pairs.csv) cover 96 layers. Flat had lower serial prover time on all 96. The aggregate change was a 23.49% reduction in generation time and 72.20% in verification time. Proof payload fell by 80%. The additional same-host control for original seed 27601 verified all 80 proofs. For that trajectory, Flat took 63.930 s and the fresh tree took 86.301 s, a 25.92% reduction for Flat.

| Across six runs | Flat | Tree |
|---|---:|---:|
| Verified proofs | 96 | 480 |
| Summed constraints | 87633984 | 105441096 |
| Proving seconds | 368.662866 | 481.843003 |
| Verification ms | 191.895 | 690.254 |
| Compressed proof bytes | 15744 | 78720 |

[Process peaks](results/rss.csv) were at most 2468420 KiB for Flat and 776552 KiB for the fresh tree. The observed maximum was 68.54% lower for the tree. This is a single-host comparison of maxima over three process shapes per mode. It does not predict aggregate memory with simultaneous workers. Flat is preferable here for serial cost and communication when a direct residual bound suffices. The tree offers smaller individual circuits and intermediate group checks. Any parallel latency benefit needs a separate experiment.
