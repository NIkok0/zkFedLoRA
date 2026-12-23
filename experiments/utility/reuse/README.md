# P3.2.24 | Multi-rank reuse and amortization

Base 01ed135c2a150ca5d8b7ac3f118f6473bbb344fc. From the repository root:

```sh
export GOMAXPROCS=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
V=experiments/utility/variable
D=experiments/utility/reuse
export PYTHONPATH="$PWD:$PWD/experiments/utility:$PWD/$V"
python "$D/test_reuse.py"
python "$V/build.py" /tmp/p324-bin
python -u "$D/paired.py" "$MODEL_DIR" /tmp/p324-bin /tmp/p324-run
python "$D/amortize.py" /tmp/p324-run
```

Use the P3.2.21 local TinyStories model and dataset. Keep one writer.
For recovery restore trusted round JSON files into the run directory.
Rerunning paired.py replays local training, checks state, factor and
calibration bindings, then skips completed rounds. Keys are local to
one run. Never publish the binary directory, salts or raw witnesses.
Checkpoint digests check file integrity, not cryptographic validity.
Each record is released only after four successful verifications and
four altered-state rejections. A JSON archive supports log checks,
not offline re-verification of proof bytes.

## Design fixed before comparison

- Three failed seeds (34102, 34107, 34108) with the original windows,
  4/11/4/11 clients and two layers. Use both P3.2.23 adaptive trajectories.
  With dual choose capacity 9, with svd choose capacity 10. No retraining
  at fixed capacity. Compare only within a trajectory.
- One exact-shape and one capacity proof for each layer, using identical
  Q16 products, sketch, commitment and limits (0.002 each). Reverse which
  arm runs first across the two layers of every round. Hold the backend
  fixed (shared Gram at 4, dense at 11). Reuse identical keys across arms.
- The host appends zero rows to A and zero columns to B and authenticates
  both active and encoded dimensions in the state. The circuit proves
  the aggregation bounds on authorized capacity factors. It does not
  independently enforce padding zeros or prove minimal rank.
- Main cost model for each policy and arm: pay compile + Groth16 setup
  once per unique circuit shape, then accumulate Prove + Verify over
  identical 12-round workload repetitions. One repetition comprises
  three independent four-round chains. Report first cheaper integer
  repetition and prefix sensitivity. Projected repetitions are not
  additional measured rounds. Treat an adverse or zero marginal saving
  as no finite crossover when startup is higher.
- Disk I/O, worker admission, host training and IPC are excluded from
  this resident-key model. Report a separate sensitivity for a three-worker
  LRU using measured admission latencies. The paired run shares a cache,
  so raw paired cache misses do not represent isolated deployments.
- Timings are descriptive for these three selected seeds and this host.
  Test variation by seed before extrapolating. No confidence claim.

Run `python "$D/sensitivity.py" /tmp/p324-run` after analysis.
The prefix model prepays all observed shapes at the start and cycles the
ordered 34102, 34107, 34108 traces. first_round is the earliest strict
win. stable_round is the first round after the last tie or loss. first_block
compares only at multiples of 12 rounds. Blank crossover cells denote no
finite persistent win. Paired rows remove one seed at a time and rescale
the other two to 12 rounds while holding the deployment fixed.
same_shape.csv sets savings on identical shape pairs to zero as a diagnostic.
cache.csv simulates an isolated LRU after one warmup block. Admission
includes process startup, recompilation and key load. Use each shape's
median observed reload; missing samples cost zero only in this optimistic
sensitivity, with the number of such events shown in unmeasured.
The main thresholds table instead leaves an unmeasurable LRU saving blank.

## Supplemental admission measurement

The exact 11-client 9-to-10 shape is visited only once in this workload.
After paired timing, run the optional probe below before generating final tables.

```sh
python "$D/reload_probe.py" /tmp/p324-bin /tmp/p324-run/reload_probe.json
python "$D/amortize.py" /tmp/p324-run
python "$D/sensitivity.py" /tmp/p324-run
```

The probe creates a fresh setup and times three complete worker restarts using
the run-local key. Only the median admission time replaces a missing reload
sample. The probe setup and VK do not enter main proof or startup totals.
Remove the probe JSON in a scratch copy to recover the optimistic zero-cost
missing-sample sensitivity. With the archived P3.2.23 proofs.csv, run
`python "$D/compare_baseline.py" /tmp/p324-run /path/to/p323/proofs.csv`.
To audit GitHub checkpoints without rebuilding, use the two analysis scripts
on a private copy of experiments/results/utility/reuse. The startup totals
deduplicate by shape using the first recorded setup. They describe a planned
deployment with persistent keys even if a future replay spans multiple hosts.
