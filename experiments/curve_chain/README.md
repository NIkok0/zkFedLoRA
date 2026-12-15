# P2.9.2 — BLS12-377 → BW6-761 recursive aggregation

Replays the original TinyStories panel (seed 27601, mid5) and selects round two, v_proj, width 64, rank 5. Four groups of four simulated clients feed one root. The five proofs share an inner verification key. Run from the repository root with the [CPU training dependencies](../hierarchical_loop/), the local model/data cache and the Go toolchain specified by proof/go.mod. Use a fresh directory outside Git.

```bash
bash experiments/curve_chain/run.sh "$ROOT" "$PRIVATE/chain292"
```

The host checks the pinned original anchor, scheduled radii, candidate and exact residual, then checks each input and output against its BN254 commitment. It hashes the same packed factors under BLS12-377 Poseidon2. The outer circuit checks five Groth16 proofs with subgroup checks under a fixed inner key, exposing five ordered, canonical authorizations. Their expected values bind the selected tree. The verifier must independently trust the authorization list and outer key. The recursive proof alone does not attest to the host's BN254 conversion, tree construction, local SGD or other rounds. Fresh single-party setups are for experiments only.

Keep raw updates, private witnesses and the working directory private. To verify independently, take only public/auth.json, public/outer.vk and public/outer.proof. Obtain the SHA-256 of the pins file from a trusted source (two GNU sha256sum lines for auth.json then outer.vk). The verifier recomputes this fingerprint from the actual files. Each new setup changes it.

```bash
bash experiments/curve_chain/verify.sh "$PUBLIC" "$TRUSTED_SHA256"
```

The outer test rejects a proof swap and a scalar shifted by the inner modulus. Verification tests five input substitutions, a bit flip, truncation and trailing data. After warm-up, bench.log records 50 alternating pairs in nanoseconds (five direct verifications, one recursive verification). Timings include public witness construction, proof decoding, canonical encoding checks and verification with keys in memory. Payload excludes keys and authorizations. The summary reports the median of paired ratios and nearest-rank p95. Outer process peak RSS is cumulative. Compare with [P2.9.1](../recursive_tree/) keeping curve, serialization checks and run conditions in mind.
