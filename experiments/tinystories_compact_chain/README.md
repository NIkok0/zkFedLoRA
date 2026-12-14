# P2.4 TinyStories-1M dynamic compact chain

Run `python experiments/tinystories_compact_chain/test_collect.py` to check the published tables. Run `python experiments/tinystories_compact_chain/collect.py` to rebuild rounds.csv and summary.csv. These standard-library checks do not verify cryptographic proofs.

## Private reproduction

Run `bash experiments/tinystories_compact_chain/replay.sh ARCHIVE_ROOT NEW_WORK_DIRECTORY` at repository root in the training environment with Go on PATH. This creates a fresh rank-4 setup and replaces the public experiment tables. The archive needs the tiny-stories-1m model and validation file, mandatory/private witnesses, dyn reference candidates, pins and 5-5 minimum prover, aggregation-closed-loop/gram-keys, min-keys and the p23/current compact5 executable and keys5. The executable and keys must use the same Q16 and bridge profiles as the resident experiment. Keep keys, witnesses and raw training records private.

The existing-work resume entry point is `python -m zkfedlora.tinystories_compact_chain ARCHIVE_ROOT WORK_DIRECTORY`. It recomputes training, checks saved inputs and timings against stored proof hashes, and revalidates receipts and successors. Save a trusted copy of the domain before auditing. Run `python -m zkfedlora.tinystories_compact_audit ARCHIVE_ROOT WORK_DIRECTORY TRUSTED_DOMAIN_JSON` followed by `python experiments/tinystories_compact_chain/collect.py WORK_DIRECTORY`. The published domain pins this run's keys. New setup randomness produces different pins and state hashes.

## Scope

One seed (20261214), four clients, two local steps, final-block out_proj and v_proj, eight rounds. Local steps share the TinyStories forward and backward pass. The observer checks dense versus low-rank arithmetic and each recomputed Q16 witness field except the fresh salt against the prior experiment. Candidate factors are recomputed and compared with the prior trajectory. Both per-layer gates must pass before continuing. The Python driver coordinates the two proof chains. The proofs cover projection steps and bounded aggregation, not execution of the entire Transformer, dataset membership, SVD algorithm execution or the held-out evaluation.

The output projection stays at rank 4 with Gram upper bounds. Value projection lifts from 4 to 5 and stays at 5. Its eight minimum-rank certificates include lower bounds excluding rank at most 4 at the fixed squared-error budget. The independent traversal starts from both genesis authorizations, checks each schedule and re-derives all 16 successors including the terminal checkpoints. It also runs the fixed-rank chain verifier on out_proj. Six negative trials at round 2 substitute archived certificates, change the authorized threshold or use archived parent plans. All must reject with the expected reason and issue no successor.

## Interpretation

The public zk.csv matches the prior dynamic trajectory at every round. This is a matched single-seed experiment. Timers are shared CPU wall times. The 128 local requests total 3,390.04 seconds excluding worker startup. The 16 aggregation proof commands total 799.72 seconds including process startup and key loading. There is no matched baseline for latency here. The timing columns for admission, advancement and re-audit include repeated checks.

Uploads count serialized bundles, statements and JSON adapters. Publications count round plans, receipts, aggregation plans, proofs and candidates once. Exclude setup, key distribution, local schedules, transport and retries. The observed transcript is 1,724,285 bytes. Plan JSON serialization alone accounts for 1,946 fewer bytes than the prior accounting. Holding the prior plan sizes fixed gives 1,726,231 bytes, a 66.876% reduction, exactly the earlier projected dynamic total. The proof bundle reduction is independent of this formatting difference.
