# Aggregation width experiment

From the repository root, run `bash experiments/aggregation_width_panel/replay.sh NEW_WORKSPACE` with the project Go toolchain, Linux and NumPy installed. Use a fresh directory. Setup creates new shape-specific keys. The recorded rank-8 Dense and Gram runs reused the earlier eight-client keys at width 64. Replay creates those keys from scratch unless ARCHIVED_R8 points at the compatible clients8-rank8 directory. To recompute the summaries from the CSV data alone, run `python experiments/aggregation_width_panel/test_panel.py` and `python experiments/aggregation_width_panel/collect.py experiments/aggregation_width_panel`.

## Conditions

- Square width 64, 128, 256 or 512. Four or eight equally weighted clients. Each output keeps the input rank (4, 5 or 8). Compile flags include zkfed_min_keep. The joint circuit uses three spectral terms and full tail Gram matrices.
- Dense and low-rank (Gram) prove the Q16 squared residual is within the authorized limit. Minimum uses Gram plus a strict lower bound excluding rank r-1. Each shape requires the appropriate trusted verification key. Only the joint circuit certifies minimality.
- The full grid counts compiled BN254 R1CS constraints. Compilation times and RSS are diagnostic and can include effects from concurrent setup. The proof subset deliberately includes a narrow high-rank case where Gram is expected to lose. No training, client-admission proof or private historical inputs are required.
- The synthetic factors use NumPy seed 20261211, shared random integers in [-4096,4096] and independent perturbations in [-96,96]. Both references check the same SVD-derived Q16 output. The threshold is floor((clients × 2^32 / 500)^2), a normalized Frobenius tolerance of 0.002. The lower bound uses integer dominance checks on balanced directions. All three proofs bind the same public plan per shape.
- The three trials cycle the execution order. Peak RSS comes from Linux VmHWM, in KiB. The summaries take the median of each metric. Prove time includes CLI startup, loading the constraint system and proving key, witness processing and proof serialization. Core time is the gnark prover timer inside that interval. Verification time covers a separate CLI invocation. Setup, SVD and direction generation are excluded. A threshold swap verifies the original proof against a different plan with threshold equal to the measured residual minus one. This checks plan binding.
- Do not extrapolate time or proof memory from compile-only points. The test compares aggregation arithmetic at selected matrix sizes, not larger trained language models or network performance.

## Count consistency check

For width d and concatenated inner dimension h = (clients + 1) × rank, the Dense residual requires d²(h+1) multiplications. The Gram residual uses h(h+1)/2 upper-triangular pairs, each costing 2d+1 multiplications. The implementation also emits a constraint when a linear combination reaches 300 terms. The independent check in collect.py accounts for these compressions and cancels the common authorization, range and input checks. This check does not replace circuit compilation.

## Recorded run

The three rank-4 groups completed before a worker restart. All nine rank-8 trials ran on the restored worker using the original fixture and matching keys. CPU contention was substantial on the restored worker. Keep the rank-8 timings in the raw data, but do not use them for speedup claims or for direct comparisons with the rank-4 timings. The circuit counts are unaffected. No timing samples were dropped.

The replay command also runs recheck.py, which rereads every saved proof with its verification key and checks rejection against a different threshold. The public recheck.csv contains only digests and outcomes. Rerunning setup randomizes keys and proof digests. Neither the data summaries nor the hashes alone are a substitute for verifying the proof files.
