# P2.9.1 — five BN254 Groth16 proofs in one BN254 Groth16 proof

The pilot uses the original TinyStories seed 27601, round 2, v_proj from [P2.7.6.5](../hierarchical_proofs/panels/README.md). All four groups and the root have the same rank 5 to 5 verification key. The circuit fixes that key as a constant. It verifies five private proofs with subgroup checks, each against a separate ordered public authorization scalar. The five statements are reconstructed by the verifier from the trusted anchor and the original Adaptive-64 schedule, including the four intermediate commitments shared with the root. The verifier must enforce the intended plans and the outer key pin. Accepting arbitrary authorizations would only prove five unrelated statements.

The outer proof compresses the proof payload. It does not remove public metadata or key distribution, certify local SGD, validate an arbitrary data source, or aggregate all eight rounds. There is no privacy claim for the archived public inputs. Setup is a local experiment without a multiparty ceremony. Other ranks or key sets require a compatible outer circuit and setup.

## Reproduction

From repository root with Go dependencies and Python 3.10+, use a new private work path.

```bash
bash experiments/recursive_tree/run.sh "$PRIVATE/new-recursive-tree"
```

The build uses a disposable local copy of the pinned gnark module. A Go overlay splits the two BN254 setup batches into contiguous chunks of 262144 scalars, preserving base, scalar order and output order. It leaves the module cache intact. The public verifier and timing benchmark use the stock library. Only the optional TREE_CHECKPOINT variable requests serialization of a large proving key. Use a fresh absolute path for it. A fresh setup produces a different outer key.

To verify an existing result, obtain the expected outer verification key SHA-256 independently from the trusted setup producer. Use a trusted repository checkout for the inner anchor. Supply a directory with outer.vk and outer.proof. No inner proof files are passed to the outer verifier.

```bash
bash experiments/recursive_tree/verify.sh "$EVIDENCE" "$EXPECTED_VK_SHA256"
```

The benchmark checks one warm-up pair followed by 50 alternating-order pairs with loaded verification keys, decoded plans and compressed proofs in memory. Each measurement includes public witness construction, frame checking, deserialization and cryptographic verification. It excludes plan derivation, startup and disk reads. Samples repeat a single instance. The paired speedup is the median of individual time ratios. The separate profile mode solves the circuit, then checks that swapping two inner proofs fails with the original public authorizations.

```bash
cd "$PRIVATE/new-recursive-tree"
RECURSIVE_TREE=profile GOMEMLIMIT=6400MiB ./tool -test.run '^TestRecursiveTree$' -test.v
```
