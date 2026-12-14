# P2.6 — proof scaling on synthetic fixtures

Run `bash experiments/proof_scaling/replay.sh` from the repository root on Linux with the proof module's Go toolchain and Python 3.10+. It generates fresh setups and replaces the CSVs only after all groups validate. To validate the published CSVs and regenerate just the summary, run `python3 experiments/proof_scaling/analyze.py`. No model download or private training archive is needed.

This is a single-host CPU experiment (AMD EPYC 9V74, Go 1.26.8, GOMAXPROCS=8). Compare the separate [real TinyStories ablation](../tinystories_ablation/) for training-derived inputs. No new training run, network traffic or multi-host scaling is measured here.

## What each file measures

- **matrix.csv** — Tokens × width × logical rank. Signed Q16 fixtures use seed 8743 and vary the first X entry per trial. Rank 5 is zero-padded to capacity 8. Mode 0 is batched low-rank opening, mode 1 uses the joint folded layout. The four output tensors must hash identically. Both algorithms use the same statement and commitments per pair. The summary adds the single shared commitment time to each proving time. Witness generation is excluded. Wide low-rank graphs retain the 4096-element hidden vector limit.
- **mask.csv** — Standalone masked MLE on a fresh random vector at the matching padded length. Bytes include the field evaluation. These timings are not added to matrix times or used to estimate an end-to-end result.
- **full.csv** — Eight tokens, rank 4, variable base weights. Four cyclic token windows from the demo decoder yield deterministic projection statements. A zero salt is used only for the public synthetic fixture. The test directly instantiates the original and compact circuits with separate Groth16 setups, without changing the production compact CLI. It times the same in-memory linked projection path as the archived ablation. Verification includes matrix, bridge and arithmetic checks. The proof covers one projection step given X and G. It does not prove the decoder that supplied those tensors. Setup, disk I/O and training are excluded. Mode 0 uses the original vector response and mode 1 the compact opening.
- **agg.csv** — Width 64, rank 4 for clients and candidate, unit weights, signed factors from −128 to 128. The threshold is the independently computed integer sum of squared residuals before division by the total weight squared. Both circuits must accept equality, reject one less when solving and reject reuse under the changed public input. Every mode has its own setup and runs its three trials together, alternating mode order between adjacent client counts. Setup time is repeated in each row for reference. The 8-client group was repeated separately because an initial timing overlapped with a compilation. Only the isolated repeat is summarized.
- **cross.csv** — Additional R1CS compilations around the predicted crossover. No proving or verification timing at 14 or 15 clients.
- **summary.csv** — Per-mode medians and median of matched base/alternative time ratios. Above 1 favors the alternative. For aggregation, base is Dense and alternative is Gram. Matrix and full projection alternate ordering and have four timed pairs per shape. Each mode excludes one warmup. All measured positive checks must pass. Matrix, standalone opening and full projection tests also reject last-bit mutations outside timers. These small samples are descriptive.

## Crossover hypothesis

For a square width d and concatenated rank K (including the candidate), Dense uses d²(K+1) residual multiplications. Gram uses K(K+1)(2d+1)/2 by symmetry. The latter wins this count when K < 2d²/(2d+1). These operations exclude shared checks and compiler overhead. At width 64 and rank 4, K = 4(clients+1). The formula predicts a change between 14 and 15 clients. Timing may change elsewhere.

## Observations

All 44 matrix pairs favored folding for proving, with per-shape median paired speedups of 3.52–5.11×. In the linked test, the compact mode won 4/4 proving trials at width 64 and 3/4 at width 128. Paired generation ratios were 1.1871× and 1.1128×. Verification ratios were 2.4837× and 2.2786×. The compact bundles were 8,348 and 8,892 bytes. The arithmetic constraint count within each pair was unchanged.

At 14 clients Gram saved 13,793 constraints. At 15 it cost an extra 2,073. At 16 it cost an extra 20,004 but still proved faster in two of three trials. The constraint crossover cannot be used as a latency cutoff without more timing evidence. Both aggregation circuits emitted 164-byte proofs.
