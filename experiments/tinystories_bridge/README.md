# P2.2 Compact bridge replay

## What is checked

The archived projection statements are v3 packed Q16 steps. We reuse the P2.1 value-projection inputs for clients 7, 9 and 11, steps 0 and 1. Rank 4 uses dynamic round 1, rank 5 uses dynamic round 2 with capacity 8, and rank 8 uses fixed8 round 2. The test generates fresh Fold proofs. In each pair, the full-response and compact paths share one step, matrix proof, tensor commitments, mask and bridge challenges. Each rank has one excluded warmup.

Let the existing bridge mix be M and the existing response be R = mask + e M. Reconstruct its Pedersen commitment from the mask point, the original tensor commitments and the original challenges. After fixing that commitment, derive nine multilinear coordinates from a separate transcript containing the application context, challenges, commitment and dimension. The prover sends the public evaluation y of the already masked R and one hidden opening against the commitment to y with zero blinding. The response blind remains private. The verifier reconstructs the coordinates and the evaluation commitment. The circuit computes R internally and folds adjacent entries with the same coordinates, least significant bit first. It enforces that the final scalar equals y.

The new check is probabilistic. For two fixed differing 512-entry vectors their multilinear difference is nonzero with total degree at most nine. The random-point collision bound alone is not a security proof for adaptive Fiat–Shamir transcripts, hiding, knowledge extraction or composition with Groth16. Require fresh masks, fixed verification keys and verifier-derived public inputs. Reusing a mask for distinct statements is outside this experiment.

The ZBC1 frame replaces the 512 field responses and one blind response with 32 bytes of evaluation and 772 bytes of hidden opening. The lengths of the other sections are unchanged for the same matrix policy. The compact circuit has a distinct public input layout and requires a new Groth16 setup even if constraint counts agree. The archived command-line protocol remains unchanged.

## Reproduction

From the repository root with the private archives used by tinystories_bundle, run the following commands. Each shell script replaces its own CSV results. No setup keys or private inputs are published.

```sh
bash experiments/tinystories_bridge/replay.sh ARCHIVE_ROOT
bash experiments/tinystories_bridge/full.sh ARCHIVE_ROOT
python experiments/tinystories_bridge/summarize.py
```

The public summary script checks the 18 paired rows, the P2.1 matrix lengths, the original protocol payloads and both projected transcripts. The projection holds every other byte count fixed including a 164-byte arithmetic proof. It does not measure network traffic.

## Timing and validation

Each paired trial checks a fresh Fold proof, solves both linked projection R1CS instances and removes the original response and blind before compact verification. Negative cases change the evaluation, change the opening, truncate or extend the frame, change the statement, swap tensor commitments, and supply a wrong circuit evaluation. Verification timings include recomputing challenges and the response commitment. Extra proving time is the incremental work to produce the compact opening after the legacy response is available. It includes recomputing the challenges and commitment. These timers exclude compilation, R1CS solving, matrix proving and Groth16. Timers are medians per rank on a shared CPU host with GOMAXPROCS=8. The baseline verifier runs first. Background load and overlapping jobs limit timing comparisons.

The separate full test uses dynamic round 1, client 7, step 0, v_proj. It generates a new setup, serializes a real Groth16 proof, reconstructs all public inputs from the statement and compact frame, and verifies the matrix, response and arithmetic proofs together. It checks separation from the old frame and rejects mutations to magic, evaluation, opening, matrix and arithmetic sections. Its proving timer covers only Groth16. Its verification timer covers all three checks with parameters in memory. This is one projection step, not an eight-round training replay.

## Observed results

All 18 paired trials passed, including the seven negative checks per pair. Response plus blind shrank from 16,416 bytes to 804. Public input counts excluding the constant fell from 518 to 16 with unchanged constraint counts in all three builds. Incremental opening generation medians were 357.7, 763.8 and 196.2 ms for ranks 4, 5 and 8. These non-monotonic numbers reflect noisy measurements. The compact verifier median exceeded the old verifier median at every rank.

The rank-4 full check measured 8,348 bytes with 17.815 s for the arithmetic prover alone and 64.449 ms for combined verification. Setup took 333.068 s. All five section mutations and both cross-format checks were rejected. The 7,452-byte rank-5 and rank-8 bundle sizes remain estimates. The 66.876% projected dynamic transcript reduction versus archived data includes both Fold and the compact bridge. The bridge alone saves 53.653% versus the projected Fold transcript.
