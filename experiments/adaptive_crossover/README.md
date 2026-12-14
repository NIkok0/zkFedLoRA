# Adaptive aggregation — constraint crossover and timing pilot

## Policy

The public shape has input width m, output width n, C accepted clients of the same rank r, and candidate rank s. Let K = Cr+s. The selector counts mn(K+1) Dense residual multiplications and K(K+1)(m+n+1)/2 symmetric Gram multiplications. It selects Gram (`low-rank`) strictly below the Dense count. A tie selects Dense. These counts exclude shared digest, range, weight and authorization constraints, as well as compiler overhead. The policy has no fitted timing parameters.

The aggregation CLI accepts 2–64 clients. A binary fixes both widths and the common input rank. The new `zkfed_rank16` build is tested for aggregation only. Output rank is checked by the existing plan policy, capped at 16. The rectangular selector is unit-tested, while all measured shapes are square. Rank 16 and larger client counts can require substantially more memory than the test grid.

## Use

Example for an existing authorized width-64, rank-4 aggregation plan with 14 clients. Run in the proof directory.

```bash
go build -tags zkfed_width64,zkfed_rank4,zkfed_sequence8,zkfed_packed_statement -o /tmp/agg .
/tmp/agg profile-aggregation-constraints adaptive 14
/tmp/agg setup-aggregation-error keys adaptive 14
/tmp/agg prove-aggregation-error adaptive:keys plan.json witness.json proof.bin
/tmp/agg verify-aggregation-error adaptive:keys receipt.json plan.json candidate.json proof.bin
```

Register each allowed shape once. For a lifted output add its rank after the client count at setup. The verifier derives the expected circuit ID from its build, accepted client count and authorized output rank. The registry binds this ID to the SHA-256 of the verifying key. Provision the JSON pins and verification keys from a trusted setup independently of the proof sender. Pinning cannot protect against replacing the entire trusted registry. Keep proving artifacts private. The existing authorization digest includes the round state, adapters, weights and threshold. Circuit identity is enforced by key selection outside the circuit. The 164-byte proof format is unchanged. Explicit fixed-mode key paths remain available. The resident benchmark pins one shape per invocation.

## Reproduction

From this directory, use Go 1.26.8 and Python 3.10+. Scripts target Linux. Run the timing job on its own.

```bash
bash check.sh
bash sweep.sh > sweep.log
python3 analyze.py sweep.log
bash timing.sh > timing.log
python3 timing.py timing.log
```

Without arguments the analysis scripts use the committed CSVs. The optional command `bash replay_archive.sh /path/to/private/p24 > archive.csv` needs the original private TinyStories compact-chain archive. It creates temporary keys and proofs, then verifies each against the saved receipt, candidate and plan. Only per-plan hashes and metadata are retained. The replay trusts the previously audited receipts and does not rerun local training or re-audit the local proofs.

## Evidence

- **theory.csv** gives equal-rank predictions, including 256 and 512 where no R1CS crossing was measured. Predictions above 64 clients exceed the current deployment limit.
- **pairs.csv** records 69 matched full R1CS compilations per mode. Widths 32, 64 and 128 use ranks from 2 to 16 and equal or lifted outputs. All 69 selections minimize measured constraints within their pair. The grid concentrates on crossings and is not a random workload sample.
- **crossings.csv** compares the Dense minus Gram constraint gap at the predicted last Gram client count and one client later. All 18 tested boundaries changed sign as predicted.
- **archive.csv** covers both projections in eight archived TinyStories-1M rounds. All 16 newly generated proofs verified. Four clients always select Gram here. The synthetic width-16 registry test switches from Gram to Dense at three clients and checks modified IDs, key replacement, threshold changes and resident proving. Signed endpoint tests use 64 clients at width 16 rank 2 and two clients at width 32 rank 16.
- **timing.csv** covers width 32 rank 4, 5–8 clients, unit weights, synthetic signed factors, an independent Dense integer SSE oracle and identical witnesses. Each mode has one warmup and ten timed trials per count, alternating order. Setup is repeated in the rows for reference. Setup, witness creation, serialization, registry access and negative checks are outside the prove/verify timers. Each trial rejects a threshold one below the exact SSE during solving and rejects the other circuit's verification key. Selector time measures only the arithmetic decision including timer overhead.
- **timing_summary.csv** reports median and nearest-rank P95 times, paired Dense/Gram proving ratios and percentile 95% bootstrap intervals for the median (10,000 resamples, seed 271). Ratios above one favor Gram. Regret compares the selected proving time with the faster measured time in each pair. Short single-host runs with GOMAXPROCS=8 support descriptive comparisons only.

At seven clients Dense saved 526 constraints, yet Gram proved faster in 8/10 pairs. The paired Dense/Gram median was 1.148 (bootstrap 95% interval 1.053–1.194). The intervals at five, six and eight clients include 1. This pilot does not establish a universal timing crossover. The deployed policy remains constraint-based. No timing data were used to adjust the selection rule.
