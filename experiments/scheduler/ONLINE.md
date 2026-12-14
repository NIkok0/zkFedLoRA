# P2.8.4 — online feedback for resident aggregation proofs

The policy starts from the static P2.8.3 profile. It sees only the chosen mode's completed rounds. The latency update gives each new observation weight 0.5. Once a pool is resident, staying incurs no further launch cost. Switching charges the destination's estimated launch time. A challenger must reduce predicted remaining cost by more than 5%. Observed load times update future launch estimates. Peak RSS observations can raise a mode's reserve by applying a 10% margin. This is empirical admission control, without a hard memory guarantee. The scheduler fails closed if no compatible mode remains.

Each job keeps its original proof family. A tree can change the number of workers between rounds while reusing the same pinned commitments and verification keys. Direct and tree proofs have different statements. No cross-family splicing is permitted. Flat is a fixed baseline in the 6144 MiB replay. The live job requires group certificates and admits only serial and two-worker trees at 4096 MiB. Startup includes process launch and key loading. A switch stops the old pool before loading the replacement. Final shutdown, training, setup, proof verification, offline plan preparation and network traffic are excluded.

## Reproduction

From repository root, run the following with Python 3.10+.

```bash
s=experiments/scheduler
python "$s/online_replay.py"
(cd "$s" && python -m unittest test_online test_schedule)
```

The replay fits the first four P2.8.2 rounds and evaluates the last four. Cold startup comes from the only available launch per mode. The oracle uses dynamic programming with the same initial admission set, proof-family restriction and per-entry loading charge. It optimizes time over admitted modes with full foresight. Check reported peaks separately. The spike and persistent cases multiply serial proving time by three for the first evaluation round or all four. These are synthetic sensitivity checks. The two-confirmation variant is exploratory. It requires consecutive decisions favoring the same challenger unless the active pool no longer fits.

For a fresh private run, use the same Linux, PyTorch CPU, Go and eight-CPU environment as P2.8.2. ROOT contains tiny-stories-1m. Use a fresh directory outside the repository.

```bash
bash experiments/scheduler/run_online.sh "$ROOT" "$PRIVATE/new-online"
```

The experiment uses confirmation seed 27602, eight rounds and two projections. Fixed two-worker, online and fixed serial modes run sequentially in that order. Each generates a separate set of aggregation proofs. The online policy uses the original P2.8.2 profile without reading controls. The verification script recomputes decisions from recorded observations, checks the anchor and trajectory, rejects duplicate proof bytes and verifies all proofs. These checks trust the supplied pins and training replay. They do not certify the timings or local SGD.

To check an existing records directory with trusted pins, run the following.

```bash
p=experiments/hierarchical_proofs
tools=$(mktemp -d)
bash "$p/build.sh" "$tools"
export PYTHONPATH="$PWD/$p:$PWD/experiments/parallel_tree:$PWD/experiments/flat_vs_tree:$PWD"
python experiments/scheduler/verify_online.py "$PRIVATE/new-online/records" "$tools"
```

The paired CSV replays both fixed control traces. It charges each destination's measured startup for replacement. It is separate from the live online CSV, which includes actual replacement time. The two runs can differ due to fixed order and host load. Neither repeated windows nor replay scenarios are independent replications.
