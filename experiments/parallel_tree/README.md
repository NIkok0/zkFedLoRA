# P2.8.2 — fixed CPU budget for resident aggregation proofs

This is a single-host pilot on the original TinyStories-1M seed 27601. The same 16 clients, eight rounds, two projection layers, Q16 input and output commitments and global bound as [P2.8.1](../flat_vs_tree/README.md) are used in all four runs. Flat proves a direct bound with Dense. The tree proves four group bounds followed by a root bound per layer with Gram and Adaptive-64. It additionally checks intermediate commitments. All proofs are newly generated. The trusted inputs and setup assumptions of the prior experiment apply. These proofs do not certify training.

## Execution

Each mode uses the same eight logical CPUs via Linux affinity. Within a projection, N leaf processes take four jobs round-robin on disjoint sets of 8/N logical CPUs. Each uses GOMAXPROCS=8/N. The root waits for all four responses, then gets all eight CPUs. Direct proofs use all eight CPUs. Projections and rounds execute sequentially. Worker count refers to active leaf slots per shape. Two leaf shapes and two dedicated root processes stay loaded throughout a tree run, for 2N+2 resident Go processes. Flat holds three resident processes, one per shape. Coordinator and sampler share the same CPU mask. Worker startup validates both runtime CPU count and GOMAXPROCS.

The order is serial tree, two workers, four workers, Flat. One run per mode, no warm-up discard. Mode startup includes process launch and key loading. Round wall time spans dispatch through final proof file completion and acknowledgment for both projections, including file reads, scheduling, waiting and serialization. It excludes setup, training, offline plan preparation, startup, verification and networking. CPU seconds sum user and system ticks of all workers and the coordinator across each round. Peak memory is the largest sampled sum of current process RSS in a round, including idle key holders and the coordinator. The sampler waits 20 ms between reads. Shared pages may count more than once and brief spikes can be missed. These are process-group observations, not machine-wide memory or a multi-host latency estimate.

## Public replay

Use Python 3.10+ and the repository Go toolchain from the repository root. Obtain pins and archived anchors from a trusted checkout. Verification regenerates the public plans, checks all 256 proofs, rejects duplicate proof bytes and recomputes the summary from the round logs. Timings are observations outside the proof statements.

```bash
p=experiments/hierarchical_proofs
q=experiments/parallel_tree
tools=$(mktemp -d)
bash "$p/build.sh" "$tools"
export PYTHONPATH="$PWD/$p:$PWD/experiments/flat_vs_tree:$PWD"
python "$q/verify_parallel.py" "$q/records" "$tools" > "$tools/summary.csv"
diff -u "$q/summary.csv" "$tools/summary.csv"
```

For a fresh measurement use the CPU PyTorch training environment, Linux with taskset and procfs, at least eight available CPUs and a new private directory outside the repository. ROOT contains tiny-stories-1m. Setup keys and proofs are randomized.

```bash
bash experiments/parallel_tree/run.sh "$ROOT" "$PRIVATE/new-run"
```

## Measurements

[Summary](summary.csv) and [round logs and proof bundles](records/) cover a single paired trajectory. All 256 proofs passed fresh public replay.

| Mode | Mean resident round (s) | CPU seconds over 8 rounds | Peak summed RSS (MiB) | Launch and load (s) | Launch plus 8 proving rounds (s) |
|---|---:|---:|---:|---:|---:|
| Flat | 7.75 | 400.73 | 5510 | 52.64 | 114.64 |
| Serial tree | 10.44 | 509.69 | 2208 | 16.05 | 99.55 |
| Two workers | 9.85 | 494.10 | 3328 | 23.53 | 102.34 |
| Four workers | 10.27 | 524.96 | 5453 | 36.90 | 119.08 |

Flat was fastest on all eight resident rounds. Two workers beat serial on seven of eight rounds and reduced total resident time by 5.61%. The four-worker configuration used more CPU time and memory than two workers. With one launch included, serial tree was fastest for this eight-round job. This ranking depends on key residency, launch order and batch length. The comparison cannot establish an optimal worker count for other hosts or workloads. No distributed speedup claim follows.
