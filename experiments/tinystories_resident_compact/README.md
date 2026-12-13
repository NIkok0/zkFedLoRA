# P2.3 Resident compact projection replay

The opt-in Go build tag `zkfed_compact` selects ZBC1 for the linked projection commands. It requires packed v3 statements, reused statement bindings, packed bridge traces, sponge hashing, width 64, eight tokens and rank 4, 5 or 8. Use new per-rank keys. The normal build retains the existing proof format. Decoder membership proofs have their own path.

## Replay

From the repository root, run `bash experiments/tinystories_resident_compact/replay.sh ARCHIVE_ROOT NEW_WORK_DIRECTORY` to build both programs, generate fresh keys, regenerate proofs and replace the CSVs. Private inputs follow the tinystories_bridge archive layout. Keep the work directory private. To check the public measurements and rebuild the summary only, run `python experiments/tinystories_resident_compact/summarize.py`.

Each case reuses the original round 2 v_proj authorization, local statements, adapter JSON and private Q16 witnesses. The two cases come from different trajectories. Rank 5 uses dynamic rank with capacity 8. Rank 8 uses fixed8. Each serial worker loads one proving key and retains public matrix and mask parameters. All four clients share this process for local simulation. The experiment does not provide client isolation or measure multi-machine throughput.

The driver requires all eight proofs to pass individual verification, all four clients to be admitted and the receipt to pass independent replay. Plan, parent, adapter arrays, adapter digest, terminal statements and client adapters must match the archive. New randomized proof digests change the round state digest. Reusing the original next-round authorization would break the chain.

Each process gets a missing-witness request after its first proof. It must return an error without writing a bundle and continue serving. After positive replay, the driver substitutes a modified evaluation, a valid proof from a different step, then the legacy bundle. Each must fail standalone verification and prevent a new four-client receipt. The original bytes are restored and the positive audit is repeated.

## Metrics

Step timings cover JSON request through worker response, including witness input, Fold, compact bridge, Groth16 and output. No warmup step is excluded. CLI verification starts a fresh process. Ready time measures startup and loading through the ready acknowledgement. Aggregation and audit run separately. All use GOMAXPROCS=8 on a shared CPU host. Setup, compilation and startup are outside per-request timings. There is no paired legacy timing control.

Upload counts sum the eight serialized proofs, statements and JSON adapters. They exclude receipts, plans, setup, transport overhead, candidates and server aggregation proofs. These isolated replays test local-step proofs and the existing deterministic round averaging and receipt checks. They do not regenerate the subsequent SVD candidate, minimum-rank or Gram certificate, next-round training or perplexity.

## Observations

Both cases accepted four clients and reproduced their respective archived adapters exactly. All 16 compact proofs measured 7,452 bytes each, down from 35,868 bytes. Total uploads including metadata were 92,379 bytes for dynamic rank 5 and 109,319 bytes for fixed rank 8. The difference between the two compact upload totals is entirely adapter JSON. Same-size proof swaps across trajectories and verification key swaps were rejected in both directions by cross_rank.py.

The key directories were created about 426 s and 351 s before the final verification key files were written for ranks 5 and 8, respectively, based on file timestamps. These approximate setup intervals include compilation of constraints and serialization. Worker startup took 90.1 s and 76.2 s. Neither interval is included in the per-step medians.
