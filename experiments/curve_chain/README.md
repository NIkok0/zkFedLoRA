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

<a id="p293"></a>

## P2.9.3

Run the scaling study in a fresh private directory. The same local cache and dependencies as P2.9.2 are required.

```bash
bash experiments/curve_chain/scale.sh "$ROOT" "$PRIVATE/scale"
python experiments/curve_chain/choose.py "$PRIVATE/scale/scale.csv" --checks 1
python experiments/curve_chain/choose.py "$PRIVATE/scale/scale.csv" --checks 500 --bytes-per-second 1000000 --cold-key
```

The run order is 1, 2, 4, 8, 16, 32, then 3 to probe the small-batch crossover. Each batch is a prefix of 32 distinct authorized v_proj nodes from the same trajectory, ordered by round (2 through 8), then four groups followed by the root. The last round contributes two nodes. Each node has four inputs, width 64 and rank 5. The batch length is a proof count, independent of client count. Prefixes can end inside a round. This measures verification of an ordered set of statements, not completeness of a training transcript. A verifier needs the trusted key and ordered authorization values for the requested prefix. Single-party experimental setups must not be used for production.

The inner setup and 32 proofs are shared. Each batch length has a fresh outer setup. Three outer proofs are timed and verified, the first is retained. Run the same 50-pair protocol as P2.9.2. For one proof, the mismatch control changes its authorization instead of swapping proofs. Recheck a batch independently by supplying its size as the third argument to verify.sh. For instance, for eight proofs:

```bash
bash experiments/curve_chain/verify.sh "$PRIVATE/scale/8/public" "$TRUSTED_SHA256" 8
```

The CSV includes median prove time, cumulative process peak RSS, median paired verification savings, nearest-rank p95, proof bytes, JSON authorization bytes shared by both paths, and serialized key sizes. The break-even estimate divides median outer proving time by median paired savings, rounding up. NA indicates no positive median saving. These are aggregate compute estimates for independently repeated checks of one immutable batch. They exclude inner costs common to both paths, setup, compilation, key loading, network and concurrent execution. A cached verification decision may eliminate repeated checks entirely.

The offline selector chooses recursion only if estimated aggregate savings exceed its added proving cost. Optional throughput models a separate transmission per check, with one key per transmission only under --cold-key. Use --include-setup to charge one outer setup. It does not predict parallel latency, fit other shapes or enforce a protocol policy.

After the initial sweep, recheck.sh repeats the 50-pair measurement in reverse batch order with the same proofs and keys. reverse.csv contains new verification statistics. Its setup and proving columns refer to the initial sweep. Repeated checks characterize timing noise on one host and are not independent training samples.
