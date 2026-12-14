# P2.5 Paired projection proving ablation

Run `python experiments/tinystories_ablation/test_analyze.py` to check the public records and `python experiments/tinystories_ablation/analyze.py` to rebuild both summary tables. These checks cover input matching, balanced order, dimensions, lengths and timing consistency. The Go test handles the cryptographic checks.

For fresh measurements on Linux, run from the repository root with Go in PATH.

```sh
bash experiments/tinystories_ablation/setup.sh NEW_PRIVATE_DIRECTORY
bash experiments/tinystories_ablation/replay.sh ARCHIVE_ROOT NEW_PRIVATE_DIRECTORY
```

The second command overwrites the timing CSVs. It needs P2.4's private projection witnesses and matching statements under p24, the compact rank-4 setup in p24/keys4 and the compact rank-5 setup in p23/current/keys5. The first command generates new standard linked setups with variable base weights. Never publish private artifacts.

## Design

The cohort is all four clients and both steps for v_proj in dynamic rounds 1 and 2. Each input is loaded once and used for all four variants with fresh proof randomness. Rank 5 has capacity 8. Do not infer a causal effect of rank from the two different rounds. Each rank starts with one excluded warmup per mode. Four rotations of a Williams design occur once per step index. Each variant occupies each position twice, with every directed adjacent pair occurring twice per rank.

- Original uses per-tensor batching with six separate sumchecks and the vector response.
- Joint combines relations by summation dimension.
- Fold adds cross-tensor folding.
- Compact adds the masked evaluation bridge.

The first three use the same linked Groth16 key and ZTL4 framing with the matrix policy selected by the benchmark. Compact uses its own key and ZBC1. Both circuit families use variable base weights, equal secret input counts and the same constraint counts per rank (659,654 and 693,598). The public input count changes from 518 to 16. This compares the original algorithm under matched setup conditions. It does not time the older archived binaries.

## Timers

All variants run in one serial Go test process per rank with GOMAXPROCS=8, loaded keys and precomputed public parameters. Wall times are microseconds. Prove covers linked witness construction, arithmetic proof and in-memory serialization. Linked includes matrix proving, trace, masking and full response construction. Compact time adds generation and local checking of the compressed response. Arithmetic covers gnark witness creation and Groth16 proving. CPU time sums user and system time across the process. Verify covers in-memory validation of statement, framing, matrix, bridge and Groth16. Each positive check is followed by a separate last-bit mutation check outside the timers. No training, setup, disk, process startup, transport or server aggregation is timed.

Summary fields report per-mode medians. The paired table reports the median of eight within-input baseline/variant ratios. Above one means faster for the variant. Wins count strict improvements. Arithmetic share is the median of individual arithmetic/prove percentages. This small single-host, single-seed study supports descriptive comparisons only. Prior experiments ran under different host loads and timing boundaries.

## Observed results

All 64 measured proofs passed, and all 64 last-bit mutations failed verification. Relative to Original, Compact won all 16 paired proving and verification comparisons. Median paired proving speedups were 1.144× and 1.1734× at ranks 4 and 5. Verification speedups were 2.6264× and 3.0771×. CPU-time ratios were 1.0683× and 1.0654×.

Fold beat Joint in every paired generation and verification comparison. Compact reduced Fold's wire size by a further 65.159% and 67.690%, but only won three of eight proving comparisons per rank. Compact's arithmetic stage occupied about 90% of elapsed proving time. Timing of this stage includes witness creation. Total proof generation gains should not be extrapolated to complete training latency.
