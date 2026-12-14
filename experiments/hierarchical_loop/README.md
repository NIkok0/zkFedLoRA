# P2.7.6.1–3 — multi-round TinyStories numerical study

## Protocol

Each panel uses 16 simulated clients, four fixed groups of four, eight rounds and two local Q16 SGD steps per client per round. TinyStories-1M's final GPT-Neo v_proj and out_proj are trained together at width 64 and sequence length 8. The original 12 draw IDs are assigned in order, four per initialization seed (27601–27603). Each draw supplies one group, with local client IDs 7, 9, 11 and 13. A unique simulated client is the pair of draw ID and local ID. The model initialization, client schedule and held-out windows are paired across algorithms. Seeds change both initialization and data assignment.

Each trajectory starts at rank 4. The flat reference compresses the 16-client matrix average by quantized SVD. The hierarchical variants first compress each group's matrix average to rank 4, 5 or 8 and compress the weighted average of these four products once more. Both flat and hierarchical methods output rank 5 on v_proj and 4 on out_proj from round one. Factor averaging retains rank 4 on both layers and is a secondary reference. Every subsequent local step uses its trajectory's own preceding state. The experiments run on CPU, using the existing TinyStories data loader, training arithmetic and Q16 SVD routine. Training mode, learning rate and projection implementation follow the original joint experiment.

The first panel reuses 768 training and 128 held-out windows from tinystories_alignment_long_horizon. The confirmation panel uses another 896 windows in the same corpus, sampled without replacement from story index 4000 onward, rejecting previously seen token-window hashes. Both panels use the same initialization seeds. This tests sensitivity to data within one corpus. It provides neither independent model seeds beyond the original three nor evidence on other models. No training inputs, raw updates or model weights are stored here.

## Decisions and metrics

For each layer the exact SSE compares the unnormalized sum of 16 client products against 16 times the output product. The integer threshold is floor((16 × 65536²)² / 500²). Each local residual uses group weight four. The root residual uses four times each intermediate candidate, with total weight 16. Radius requirements are integer ceiling square roots of the five SSEs. Fixed allocation uses floor(R/5) per node where R is the integer square root of the threshold. Grid B rounds each radius up to a multiple of floor(R/B) with an aggregate budget cap R. Oracle uses exact integer radii. All checks use integer arithmetic. The triangle bound is sufficient and potentially conservative.

Policies reuse a trajectory while they accept identical outputs. A rejected update terminates that policy's accepted prefix immediately. Subsequent candidates are measured only for paired diagnostics. Neither threshold relaxation nor fallback is applied. This is **numerical replay**. No ZK proofs, verification times, or resident memory are measured here. With fixed aggregation, proof implementations share the same numerical outputs. No claim of proving the 5→4 or 8→4/5 rank transitions is made.

- **layers.csv** contains state and input hashes, signed-product SSEs, ordered node SSEs (four groups then root), and unscaled squared distances to the same-seed flat output. State hashes cover both adapter factors. The training script verifies the data manifest and the extractor reconstructs residuals from the private updates.
- **rounds.csv** reports actual NLL and exp(NLL) on 128 held-out windows, per-round deltas, maximum layer error, combined Frobenius drift in model units and per-policy joint acceptance. A blank policy is inapplicable. These are candidate decisions, including after rejection.
- **budgets.csv** reports the three consecutive accepted lengths, strict completion counts, and per-layer false rejection on the entire matched diagnostic panel. Active counts include the first rejected round but exclude subsequent rounds. Utilization is allocated radius divided by R before acceptance, so it can exceed one. Slack uses the integer triangle radius divided by the actual norm. Budget bits are a simple fixed-width encoding of five accepted grid indices and exclude framing. A positive index reveals a radius interval of at most one bin. Publication of exact SSEs in these research tables is for diagnostics, not a privacy-preserving deployment.
- **quality.csv** gives seed means at round eight. Relative PPL differences are averaged within seeds. Eligibility requires mean NLL increase ≤0.01, mean relative PPL increase ≤1%, all three strict 8-round trajectories and grid-64 FRR ≤2%. This is a descriptive screen. The FRR observations share models and rounds.

## Reproduction

Run from the repository root using the existing PyTorch CPU environment and a root containing tiny-stories-1m. Supply two fresh private work directories. These hold raw local updates and must be kept out of Git. Each command starts three seed processes. The confirmation manifest is regenerated with a deterministic permutation.

```bash
bash experiments/hierarchical_loop/run.sh "$ROOT" "$PRIVATE/main"
bash experiments/hierarchical_loop/confirm.sh "$ROOT" "$PRIVATE/confirm"
cd experiments/hierarchical_loop
python analyze.py
python analyze.py - confirmation
python -m unittest test_results
```

The last three commands only require Python 3.10+ and the checked-in tables and manifests.

## Results

Both panels passed the grid-64 budget and quality screen for intermediate ranks 5 and 8. Rank 4 passed grid-64 yet missed both mean quality tolerances in each panel. The rank-5 mean final NLL deltas were +0.000502 and −0.000208. At rank 5 uniform allocation admitted zero complete chains in either panel. It rejected 9/48 feasible layer candidates per panel in full-trajectory diagnostics. Grid 8 and grid 64 each admitted all three runs per panel with zero observed false rejections. Grid 8 is a follow-up candidate. The preselected grid-64 gate stays unchanged. **gates.csv** reports the prespecified screen per panel.
