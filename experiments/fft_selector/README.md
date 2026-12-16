# P2.9.8 — FFT-aware Dense/Gram selection

This is a BN254 Groth16 study of the aggregation kernel. It does not reuse the BW6 recursive timings or claim to measure end-to-end training. Run from the repository root with Go and Python 3.10+ with NumPy installed. Use an unused output directory.

```bash
python experiments/fft_selector/test_selector.py
bash experiments/fft_selector/run.sh /tmp/p298-replay
python experiments/fft_selector/evaluate.py /tmp/p298-replay
```

The last command independently validates the five raw Go logs and regenerates the CSV and JSON outputs. It also works with an extracted result directory. Keep the paired source CSVs under ../backend_selector available.

## Protocol

Fit on 26 previously measured P2.7.3 shapes, including its former test and stress shapes. The 20 evaluation shapes below are disjoint from those two calibration files. Some shapes have appeared in other pilot studies. All evaluation timings are collected anew. The grid, model specification and 2% fallback are fixed across all test cases.

| Width | Rank | Client counts |
| --- | --- | --- |
| 16 | 8 | 2, 3, 4, 6 |
| 16 | 4 | 4, 6, 9, 12 |
| 32 | 4 | 5, 8, 10, 11 |
| 32 | 2 | 8, 11, 12, 16 |
| 64 | 2 | 2, 3, 4, 5 |

Use deterministic signed synthetic factors with unit weights and output rank equal to input rank. The Go harness shares the exact witness, output and SSE threshold across both modes. Each shape has a fresh setup for each mode, one discarded warm-up pair and ten alternating pairs. Each proof must verify with the right key and fail with the opposite key. Each solve with threshold reduced by one must fail. Prove time includes the internal solve and excludes setup, witness creation, independent solve, verification, serialization and selection. The policy replay charges only the selected mode per pair. This is a single-host replay with GOMAXPROCS=8. It is not a latency benchmark of an online router.

## Rules

- always_dense and always_gram commit to one mode throughout.
- min_constraints chooses the smaller compiled constraint count N. Ties favor Dense.
- monotone_fft adds D log2(D), where D is the next power of two at least N. Any positive coefficient on N and nonnegative coefficient on this FFT term give exactly the same ordering as min_constraints. This invariant is checked on every shape.
- fft_backend refits the P2.7.3 paired log-ratio ridge model on all calibration shapes. Features are the Dense/Gram log ratios of N, D log2(D), G1 A+B+K length and G2 B length, plus an intercept. The target is the median log prove-time ratio per shape. All coefficients use penalty 0.01. Predict Gram above 1.02, Dense below 1/1.02, and otherwise use min_constraints.
- no_fft omits the FFT feature and refits the other coefficients under identical conditions. Its comparison with fft_backend tests the incremental value of the feature. Estimates can change even within one domain because the fitted coefficients change.

Policy inputs are circuit sizes, domains and key lengths. Measurement of the latter requires both setups offline. The generated policy.json uses the existing backend registry schema, with one choice per tested public shape. No runtime default is changed. A trusted registry must separately supply the matching keys and policy.

## Reading results

summary.csv reports shape hits against the faster median paired ratio and total replay seconds. Positive savings favor the indicated policy over min_constraints. ablation.json compares fft_backend against no_fft. Intervals are percentile intervals from 10,000 hierarchical bootstrap samples (seed 298), resampling shapes then trials within shapes with pairs kept together. They condition on the fitted coefficients and the sampled grid. diagnostics.csv separates changes in prediction error from changes in decisions for equal and unequal FFT domains. Errors are mean absolute deviations on the log-ratio scale. decisions.csv and trials.csv support auditing individual choices. Timing winners near one are noisy. Single-host results cannot establish a general speedup.
