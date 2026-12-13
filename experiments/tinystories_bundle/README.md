# TinyStories client bundle experiment

## Reproduction

Run `python experiments/tinystories_bundle/test_audit.py` from the repository root for the public accounting checks. Run `bash experiments/tinystories_bundle/replay.sh ARCHIVE_ROOT` to repeat the private matrix trials and regenerate the tables. This overwrites the timing files. The archive must contain the two chains under `dyn` and `p0/fixed8/chains`, with private witness trees under `mandatory/private` and `p0/fixed8/private`. Setup material and private tensors are excluded from the repository.

## Archived wire data

The parser checks 256 existing ZTL4 decoder bundles in 32 round, layer and policy groups against the protocol-cost payload totals. Each group includes clients 7, 9, 11 and 13 with two steps each. The parser checks framing and all ten hidden opening boundaries. It does not reverify these archived proofs. Rank is supplied by the payload table. Ranks 5 and 8 have identical wire dimensions.

| Bytes per step and projection | Rank 4 | Rank 5 or 8 |
|---|---:|---:|
| Ten tensor commitments | 320 | 320 |
| Magic and lengths, mask point, two digests, blind response | 140 | 140 |
| Bridge response, 512 field elements | 16384 | 16384 |
| Six relations including ZMG1 magic | 10692 | 11524 |
| Ten hidden openings | 6952 | 7336 |
| Arithmetic proof | 164 | 164 |
| Total | 34652 | 35868 |

## Paired matrix replay

Each rank uses the value projection for clients 7, 9 and 11, both steps in that order. Rank 4 uses dynamic round 1, rank 5 uses dynamic round 2, rank 8 uses fixed round 2. For rank 5, A receives three zero rows and B receives three zero columns before all three variants. This tests a capacity-eight matrix relation. It does not enforce the logical rank inside that relation.

The Go test uses all six permutations of execution order after one excluded warmup per variant per rank. It checks the four raw output tensor digests across variants, verifies each proof, then flips the final bit and requires rejection. Commitments and proof randomness are fresh. No archived statements or blindings are reused.

- Point opens all 18 claims separately.
- Tensor matches the deployed matrix policy, batching the claims into ten openings.
- Joint keeps ten openings and uses the existing single-block joint layout to group products by summation dimension. Rank 4 has groups for 64, 4 and 8. At capacity 8 the last two domains coincide.

Times are wall microseconds with GOMAXPROCS=8 on a shared host. Commit plus prove excludes witness construction, setup, verification, the bridge and Groth16. IPA generator folding and cross terms are subsets of opening time. The paired table reports the median of six within-input time ratios, variant divided by base. Below one means faster. Small sample counts and host contention limit timing conclusions.

The projection table replaces only the serialized matrix section in each original transcript, holding every other length fixed. It is a size estimate. A new protocol version, linked verifier and full-chain replay are needed to demonstrate deployment. The arithmetic proof and bridge response are unchanged in the estimate. No end-to-end latency inference is made.

## Observations from this run

All 54 measured proofs verified and all 54 corresponding last-bit mutations failed. Tensor beat point in 18 of 18 paired commit-plus-prove measurements. Joint beat tensor in 9 of 18, with median ratios of 1.2731, 0.9419 and 0.9037 at ranks 4, 5 and 8. Tensor spent 91–95% of measured commit-plus-prove time on openings by rank median. IPA generator folding and cross terms together accounted for 77–80% of that stage.

Joint reduced the matrix section from 17,644 to 12,876 bytes at rank 4 and from 18,860 to 12,364 bytes at ranks 5 and 8. Projected transcript savings are 707,072 bytes for dynamic and 720,896 bytes for fixed8. This optimization benefits both policies. It does not expand the dynamic policy's absolute byte advantage.
