# P2.7.3 — Groth16 aggregation policy pilot

The optional `backend` mode uses a trusted per-shape policy exported by a CPU timing study. The existing `adaptive` policy still minimizes estimated residual multiplication count. No default has changed.

## Method

- Single AMD EPYC 9V74 environment, Linux amd64, GOMAXPROCS=8, Go 1.26.8, gnark v0.16.5, BN254. Inputs are deterministic signed synthetic factors with unit weights. Seeds in the CSV are offsets added to 20261214. One setup per mode and shape, one discarded warmup, ten measured pairs per shape, alternating order. All Dense setups precede Gram for a given shape.
- Each pair reuses one witness and exact integer residual threshold. The independent integer oracle constructs the Dense residual. Each proof must verify and fail under the other circuit key. Each circuit must fail solving with threshold reduced by one. Raw Groth16 proofs are 164 bytes. Independent solve timing runs after verification and negative checks. It is neither subtracted from nor added to proving time. Groth16.Prove includes its own solve. No training, registry lookup, transport, setup, witness construction or serialization is in the prove timer.
- The calibration grid contains 14 shapes across width/rank 16/2, 16/4 and 32/4. The eight held-out shapes use 32/2 and 32/8. Inputs and entire shapes are disjoint. `policy.py` fixes the grid, ridge penalty 0.01 and 1.02 decision band. Each shape contributes one median paired log time ratio. Predictors are Dense/Gram log ratios of constraints, domain × log2(domain), G1 A+B+K lengths and G2 B length, plus a regularized intercept. G1 Z length is domain minus one. These are actual proving-key vector lengths. They are proxies for work, not timings of individual kernels. No witness values, solve times or held-out timings enter the predictions. Both setups are required to collect these features in this pilot.
- A predicted Dense/Gram ratio above 1.02 selects Gram, below 1/1.02 selects Dense, otherwise V1 breaks the tie. Coefficients are frozen before scoring the holdout. No calibration pair crossed an FFT boundary. Its FFT term is consequently zero and cannot explain a domain jump. A separate post-calibration stress panel in `stress.csv` is excluded from training, holdout statistics and policy export.
- A hit means selecting the faster side of the median paired time ratio. A hit need not be statistically decisive. `summary.csv` sums the corresponding measured prove times across all 80 held-out pairs. This is offline replay of choices, not live policy latency. Mean pair regret is the mean percentage overhead against the faster side of each individual pair. `shapes.csv` gives percentile intervals for the median of ten ratios. `savings.csv` uses 10,000 paired bootstrap replicates (seed 273) for 100 × (1 − total V2 / total V1), resampling within shapes, then separately resampling shapes and trials. No adjustment for multiple comparisons.

## Results

V2 chose the faster median in 7/8 held-out shapes versus 3/8 for V1. Total replay time fell from 62.536 to 61.619 seconds. The 1.47% reduction has a 95% bootstrap interval of [0.09%, 2.83%] conditional on these eight shapes and [−0.32%, 3.57%] when shapes are also resampled. This small single-machine study does not establish a general speedup.

The earlier 32/4 seven-client anomaly was retested in calibration. Both domains were 262144. Gram had 150166 G2 bases versus 165014 for Dense. The new median paired ratio was 1.0284 with a 95% interval of [0.9730, 1.1144], compared with the previous 1.148. The basis counts alone do not establish causality.

At 32/8 with five clients the Gram domain doubled to 524288. The model predicted 1.0114 versus 0.7324 observed. The fallback to V1 selected Dense. This is a limitation of the time model even though the choice was correct.

## Reproduce

Run from this directory, sequentially. Python 3.10+ and NumPy are required. Omit log arguments to reanalyze the published CSVs.

```bash
bash run.sh > backend.log
python3 analyze.py backend.log
bash domain.sh > stress.log
python3 domain.py stress.log
python3 -m unittest test_policy
```

## Optional CLI

Use a separately trusted registry with its own policy.json. Pin both the policy and the per-circuit VK index independently of the proof sender. Unlisted shapes and unknown modes are rejected. The resident benchmark pins a single decision on startup. Restart it to apply a policy change. Use equivalent build flags and recalibrate for a different machine. From the proof directory, for a matching existing plan:

```bash
go build -tags zkfed_width32,zkfed_rank8,zkfed_sequence8,zkfed_packed_statement -o /tmp/agg .
mkdir -m 700 backend-keys
cp ../experiments/backend_selector/policy.json backend-keys/
/tmp/agg setup-aggregation-error backend-keys backend 3
/tmp/agg prove-aggregation-error backend:backend-keys plan.json witness.json proof.bin
/tmp/agg verify-aggregation-error backend:backend-keys receipt.json plan.json candidate.json proof.bin
```

## Additional domain diagnostic

All four width-16 stress shapes crossed from a Dense domain of 131072 to a Gram domain of 262144. Dense won all 40 pairs. The observed Dense/Gram median ratios ranged from 0.7132 to 0.7447 versus predictions of 0.9770 to 0.9885. Both selectors chose Dense throughout. The domain change also changes G1.Z length and coincides with changes in other work, so this does not isolate pure FFT latency.
