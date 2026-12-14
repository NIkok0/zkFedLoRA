# P2.7.4 — exact block Gram in one Groth16 circuit

This experiment changes the order of accumulation of the Frobenius residual. The concatenated rank axis includes the negatively weighted candidate. The circuit traverses upper-triangular tiles, uses a triangular loop inside diagonal tiles and doubles every off-diagonal entry, including every cross-tile term. Tile subtotals are field elements and can encode negative contributions. Only the final sum is compared to the authorized threshold. The final short tile is handled directly.

The original Gram implementation already streams individual dot products into an accumulator. Neither version materializes both full Gram matrices. Both versions visit K(K+1)/2 pairs. Tiling does not split the proving key, R1CS or FFT domain. It does not reduce asymptotic multiplication count. Any differences in compiled counts can include linear expression compression.

## Usage

In the Go aggregation CLI, use `block-gram:8` for eight **rank columns** per tile. Bare `block-gram` uses twice the compiled client rank. The size must be in [1, K]. Set up and distribute the corresponding trusted verification key just as for explicit Dense or Gram. The signed factors, plan, authorization hash and proof encoding are unchanged. V1 and V2 policies are unchanged. Example from the proof directory for an existing width-64, rank-4, eight-client plan:

```bash
go build -tags zkfed_width64,zkfed_rank4,zkfed_packed_statement,zkfed_sequence8 -o /tmp/agg .
/tmp/agg setup-aggregation-error keys block-gram:8 8
/tmp/agg prove-aggregation-error keys plan.json witness.json proof.bin
/tmp/agg verify-aggregation-error keys/vk.bin receipt.json plan.json candidate.json proof.bin
```

## Reproduction

Run from this directory on Linux with Go 1.26.8 and Python 3.10+. Use a fresh private work directory and run the steps serially. Setup artifacts are large and should stay local.

```bash
work=$(mktemp -d)
(cd ../../proof && go test -tags zkfed_width16,zkfed_rank4,zkfed_packed_statement,zkfed_sequence8 -count=1 -run '^TestBlockExact$')
bash setup.sh "$work"
bash bench.sh "$work" > workers.log
python3 analyze.py workers.log
python3 -m unittest test_results
```

Run `python3 analyze.py` alone to recompute the summary from the supplied trials. Separately, `bash archive.sh /path/to/private/p24 > archive.csv` requires the previous TinyStories-1M compact-chain private archive. The archive replay uses original plans, witnesses, candidates and previously audited receipts. It does not train or re-verify local updates. All 16 new block-size-8 aggregation proofs verified for the two projections across eight rounds. The test checks equality of all public archive metadata including plan hashes against P2.7.2 except for the mode.

## Measurements

- Single CPU host, GOMAXPROCS=8, gnark BN254 Groth16, Q16 signed synthetic factors, unit weights, common rank 4, width 64, 8 or 16 clients. Dense integer arithmetic independently supplies the exact SSE threshold. Each worker also rejects a one-unit lower threshold during solving and public verification on its last trial. The separate width-16 test uses unequal weights, lifted rank 5, cancellation, positive and negative cross terms, irregular tiles and exact bounds.
- Per shape and mode two fresh resident processes load the same offline setup. Each discards one warmup and records three trials. The two passes reverse mode order. The original first eight-client pass overlapped the archive replay and was replaced in full with an isolated repeat after all other workers. Original seeds and within-pass order were retained.
- The reported peak is the maximum Linux VmHWM reading after the three timed proofs in each process, including key loading, warmup and verification. Some VmHWM readings in this environment fell between samples, so use the maximum reported value. These are process-level measurements, not private witness allocations. The peak summary is the median of two process maxima. Positive savings compare against original Gram at the same client count.
- Prove and verify times are separate medians of six observations. Paired speedup is the median original-Gram time divided by variant time within each matched input. Verification, witness construction, key loading and setup are outside the prove timer. Modes run in separate processes, so matching inputs does not control host scheduling. Large time variations and only two process repetitions preclude reliable speedup claims.

## Outcome

At 8 and 16 clients, tile size 8 reduced median process peaks by 2.85% and 2.86%, respectively. At both counts the first process used more than the corresponding Gram process and the second used less. Tile size 16 raised median peaks by 3.94% and 5.65%. Neither configuration met the 30% target. Tile size 8 matched the original constraint counts exactly. Size 16 saved just one and two constraints. Neither changed the FFT domain. The observed 16-client wall-time advantage for both tiled modes also appeared for Dense and did not reproduce at 8 clients. Keep the existing default policy.
