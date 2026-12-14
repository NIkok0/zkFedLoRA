# Resource-aware proof scheduling

Use the P2.8.2 traces to estimate startup plus the requested number of rounds times measured mean latency. The default memory reserve is the maximum sampled process-group RSS plus 10%. This is an admission estimate, not a hard cap. The model covers the existing 16-client, width-64, initial-rank-4, intermediate-rank-5 workload on eight logical CPUs. Forecasts beyond eight rounds extrapolate. Use --groups to require intermediate certificates. Warm comparisons assume each candidate is separately resident.

From the repository root, run the following commands with Python 3.10+.

```bash
s=experiments/scheduler
python "$s/schedule.py" --memory-mib 4096 --rounds 8
python "$s/schedule.py" --memory-mib 6144 --rounds 8 --warm --groups
python "$s/test_schedule.py"
python "$s/evaluate.py"
```

The evaluation writes scenarios.csv and sensitivity.csv beside the script. Fit on rounds 1–4 and evaluate on prefixes of rounds 5–8. Cold cases reuse startup from round one. The oracle minimizes observed time under observed peak RSS. Regret is computed only on admitted jobs that fit. The scenarios share observations.

For a fresh eight-round cold job and control, use the P2.8.2 CPU PyTorch environment, Linux taskset, procfs, Go, a model root containing tiny-stories-1m and a new private directory. The script measures confirmation seed 27602, runs the selected mode first and then the other admitted tree mode. The verification script reconstructs the public statements from trusted anchors, verifies each proof and checks for duplicate bytes. Timings are outside the proof relation. Keep generated files private unless approved for release.

```bash
bash experiments/scheduler/run.sh "$ROOT" "$PRIVATE/new-run"
```

To run only the selected mode omit --controls in the dispatch command. Budgets admitting Flat also require the Flat setup from experiments/flat_vs_tree/setup.sh.
