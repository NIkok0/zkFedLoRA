# P3.2.23 · Variable-rank aggregation

Run from the repository root. Use the P3.2.21 TinyStories-1M model directory
(including TinyStoriesV2-GPT4-valid.txt), CPU PyTorch, Transformers, NumPy,
and the Go version in proof/go.mod. No checkpoint, witness, salts, or keys are
written to Git. Use a fresh output path for each run.

```sh
export GOMAXPROCS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
export PYTHONPATH="$PWD:$PWD/experiments/utility"
V=experiments/utility/variable
python "$V/build.py" /tmp/variable-bin
python "$V/dry_run.py" "$MODEL_DIR" # optionally append the P3.2.22 rounds.csv
python "$V/bench.py" "$MODEL_DIR" /tmp/variable-bin /tmp/variable-out
python "$V/report.py" /tmp/variable-out
```

## Frozen comparisons

Use slots 1, 6, 7 from crossover.json, failed seeds 34102, 34107, 34108,
4/11/4/11 clients, two SGD updates and the same 832 verified windows.
Rotate the three policies cyclically across seeds. Each starts from the same
Q16 product. Fixed9 adds a zero row and column before local training.
This preserves the first update's effective rank. All later rounds use the
accepted factors from their own trajectory.

- fixed9 searches the 17 projected candidates at rank 9 only.
- dual tries the original rank-8 minimax search, then the same search at 9.
- svd tries the same rank-8 search, then ordinary SVD at 9 and 10 in order.

Each round reconsiders rank 8 in the adaptive arms. Evaluate the rounded
factors against both absolute limits of 1/500 with integer comparisons.
Keep low8 Q24 directions and the Q48 isotropic tail. Both tests must pass.
Use shared Gram for four clients and dense for eleven in every policy.
This fixes the path by client count, without claiming it is optimal at every rank.

## Scope of the measurement

The build overlay specializes the existing online worker for each actual input
and output rank. Rank 10 uses the rank-9 build layout with the rank constant
changed to 10 and opening capacity unchanged at 16. No product is padded
inside the proof. The overlay leaves normal CLI builds untouched.
The warm pool shares a key across policies only at identical circuit shapes.
The setup table records compile and setup seconds once per shape. The per-policy
setup totals charge each policy for its own distinct shapes in isolation.

One proof authenticates an equal-weight aggregation and its two error bounds
against the committed activation sketch. Public authorization includes the
rank-dependent factor digests. The host links seed, round, both ranks,
prior proof hash, sketch commitment, inputs and verifier key. Both serialized
proofs must verify and reject a changed round state before the round advances.
The authorities are simulated locally. These are not recursive proofs of history,
local SGD, candidate optimality, calibration provenance or rank minimality.

gen and verify are time in milliseconds inside Groth16 Prove and Verify.
They exclude training, setup, serialization, IPC and negative checks. Constraint
totals sum circuit instances, not distinct circuits. report.py checks log
consistency, not proof bytes. Only hashes and measurements are retained.
Three selected failures and one pass per policy are descriptive measurements.

## Memory and replay

Keep at most three processes alive. A private run-scoped directory under the
binary directory stores each key pair on first use. On a cache miss, rebuild
the same constraints, reload the keys and check the pinned verification key,
domain and count before submitting a witness. Allow several GB of local disk.
The cache is removed on normal exit. Never commit the binary directory.
setup.csv records only the first setup per shape. File I/O and subsequent
reloads are outside the timed prove/verify regions. Summing these regions
does not measure end-to-end latency.

## Resume after a host change

Run `python "$V/resume.py" "$MODEL_DIR" /tmp/variable-bin /tmp/variable-resume`
in place of bench.py. Copy completed p323-*.json records to trusted private
storage outside the host. Restore them in that same output directory before
restarting. A record is published atomically after both layers verify in all
four rounds. Incomplete chains restart from their seed. Only run one writer.
No key material is exported. Checksums and continuity checks detect accidental
damage, not forgery. Never accept untrusted records as proofs. Resume with
the same source and runtime. New keys for the same shape count separately
in setup totals, so check setup.csv before comparing runs across hosts.
Run test_resume.py to exercise the record validator with synthetic inputs.
