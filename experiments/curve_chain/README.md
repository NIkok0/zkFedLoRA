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

<a id="p294"></a>

## P2.9.4

Compare the P2.9.3 public vector with one Poseidon2 digest for prefixes of 4, 8, 16 and 32 nodes. Use a private P2.9.3 directory produced by scale.sh, including raw replay inputs. Both circuits use exactly the same BLS12-377 proofs and inner verification key. Give the digest run a new directory.

```bash
bash experiments/curve_chain/digest.sh "$PRIVATE/scale" "$PRIVATE/digest"
bash experiments/curve_chain/verify_digest.sh "$PRIVATE/digest/32/public" "$TRUSTED_SHA256"
```

Only root.bin (48-byte canonical big-endian BW6-761 scalar), digest.vk and digest.proof are needed for independent verification. Supply the SHA-256 of the two-line GNU sha256sum output for root.bin then digest.vk from an independent trusted source. Never trust a pin just because it accompanies a proof. Each batch size has a separate experimental setup. Retain the raw updates, factors and private replay only in private storage.

### What a verifier learns

The outer circuit verifies an ordered vector of proofs under one fixed key. It range-checks each private BLS scalar and exposes only the Poseidon2 Merkle–Damgård digest over BW6-761 scalars. Its fixed-length input consists of the domain string zkFedLoRA/v1/27601/v_proj/64/5 as a big-endian integer, batch length and one packed block per position. For zero-based position i the block is

```text
authorization + 2^253 * (round * 65536 + position * 256 + parent)
round = 2 + floor(i / 5)
position = i mod 5
parent = 255 for the root at position 4, otherwise 4
```

Every block fits without reduction. The domain, batch length and slot tags are circuit constants. The host independently rebuilds expected roots from the pinned replay, checking BN254 references, BLS authorizations and equality between group outputs and corresponding root inputs for complete rounds. digest_check.sh compares each expected root against the public value. The prefix may stop partway through a round. The circuit commits to topology and order but cannot open the inner authorization to check factor equality on its own. The expected root and key therefore remain trust inputs. A prover-selected root proves no particular training schedule. This does not prove local training or continuity between rounds.

### Measurement

digest.csv reports both the original vector run and fresh digest run. Proving medians use three samples per shape from separate runs, so differences include machine variation. Verification directly alternates the two serialized outer proofs with loaded keys and decoded inputs in memory for 50 pairs per shape, then repeats in reverse shape order. Timings include public witness construction, canonical proof decoding and verification. They exclude reconstruction of the trusted root.

The warm byte model adds the proof to fixed-width BW6 public elements (48 bytes each). The cold model adds the serialized key once. For an optimized baseline, vector_compact_B counts 32 bytes per BLS authorization before lifting into BW6. vector_json_B counts the actual previous JSON encoding. These exclude transport framing and fingerprints. Where verifiers already have the full statement and keys, both methods need transmit only the proof.

Negative controls retain the expected root while swapping or duplicating proof/authorization pairs, substituting a later round when available or changing the proof alone. A shorter-prefix digest tests an omitted tail against the fixed-length circuit. A noncanonical scalar is tested even with a recomputed digest. Independent verification also checks a changed root and mutated, truncated and extended proof frames.

<a id="p295"></a>

## P2.9.5

Run two complete four-group trees from rounds 2 and 3 of the pinned original TinyStories panel. The run rebuilds the local trajectory and both proof systems. It needs the same CPU model cache and toolchains as P2.9.2. Use a fresh private path outside Git.

```bash
bash experiments/curve_chain/tree.sh "$ROOT" "$PRIVATE/tree"
bash experiments/curve_chain/verify_digest.sh "$PRIVATE/tree/public" "$TRUSTED_SHA256"
python experiments/curve_chain/tree.py "$PRIVATE/tree"
```

The linked inner proof exposes nine scalars to the recursive verifier. The original authorization is followed by four adapter commitments, a candidate commitment, a common weight, the starting ID offset and an integer radius. The circuit reopens the authorization with those commitments under the same Poseidon2 encoding, checks consecutive client IDs and equal weights and enforces threshold = radius squared with a 28-bit radius. This binding assumes collision resistance. Only the final root is public outside recursion. Never distribute private replay files, node metadata or working directories.

The BW6 circuit verifies all ten subproofs with canonical scalars and subgroup checks. For each round it checks four groups of four clients with offsets 0, 4, 8, 12 and weight 1, followed by the root with offset 0 and weight 4. The four group output commitments must equal the respective root inputs. The sum of the five radii must fit floor(16*2^32/500) separately per round. Adding the four group residuals to the weighted root residual cancels the intermediate products, so the triangle inequality gives a sufficient global error bound. This bound may be conservative.

### Controls and interpretation

The ablation uses identical linked subproofs and omits only the tree rules. Both variants rehash each altered batch before testing constraint satisfiability. Tests replace a root input with a sign-flipped factor pair preserving the product, lower all root weights to one, give the root the entire budget, duplicate a group or substitute the next round's group. All substituted proofs are individually verified. The ablation is a solver check. No invalid external proof under the original trusted digest is implied. The separate P2.9.4 baseline uses its original one-scalar inner interface, fresh keys and exactly the same honest root. Its timings are separate runs. Only the linked run includes the extra negative-control subproofs, excluded from the honest timing sum.

Each public directory uses the same verifier format as P2.9.4. Authenticate both the expected root and the correct circuit key independently. The baseline key does not enforce linkage. The trusted root still selects the panel, ordered states, client commitments and output. Neither scheme proves local SGD, inter-round state transitions or completeness of any rounds outside the two selected trees. Experimental single-party setup only.

<a id="p296"></a>

## P2.9.6

Run a matched three-way comparison on the same two complete trees as P2.9.5. Use the same model cache, Go and training dependencies and a fresh private directory.

```bash
bash experiments/curve_chain/compact.sh "$ROOT" "$PRIVATE/compact"
python experiments/curve_chain/compact.py "$PRIVATE/compact"
bash experiments/curve_chain/verify_digest.sh "$PRIVATE/compact/split/public" "$TRUSTED_SHA256"
```

The reference uses the original linked circuit. The packed circuit uses one verification key for all roles. The split circuit fixes a group key and a root key in the outer circuit, choosing by position. All three expose only the same ordered digest to the final verifier. The verification key for the intended circuit and the expected root must be authenticated together. A matching digest alone cannot select the policy. Do not distribute private node files.

| Node interface | Authorization | Metadata | Adapter commitments |
| --- | --- | --- | --- |
| Reference | 1 | 3 | Four inputs and one output |
| Packed | 1 | 1 | Four inputs and one output |
| Split group | 1 | 1 | Group output |
| Split root | 1 | 1 | Four group inputs |

Metadata uses radius in bits 0–27, weight in bits 28–43 and ID offset in bits 44–47. The inner circuit decomposes a 48-bit scalar. The outer circuit range-checks each component before recomposition and checks the canonical scalar for the recursive verifier. This encoding assumes the fixed 16-client policy. Both compact circuits still check the original complete authorization against the local private factors. Only commitments needed for a parent-child equality travel across the split interface. The outer circuit fixes unused local entries to zero and enforces the P2.9.5 connections, ID offsets, weights and per-round budgets.

Each compact run rejects isolated changes to the metadata fields, a bit above the encoding and one exposed commitment for representative group and root assignments. Each outer run repeats the five recomputed-root solver controls with tree checks disabled then enabled. The honest outer proof is produced three times and verified, then the first proof is checked from its public directory. Timings are sequential single-host samples. Outer tests run split, packed, then reference. The split inner setup total charges both keys. Honest inner totals exclude the three extra proof fixtures. Peak RSS is for the outer process including the solver ablation. The experiment tests fixed-shape linkage, not local SGD or inter-round state continuity.

<a id="p297"></a>

## P2.9.7

Use the private split directory from P2.9.6. Keep both directories outside Git. No retraining or inner setup is needed when those files are available.

```bash
bash experiments/curve_chain/fft.sh "$PRIVATE/compact/split" "$PRIVATE/fft"
python experiments/curve_chain/fft.py "$PRIVATE/fft"
bash experiments/curve_chain/verify_digest.sh "$PRIVATE/fft/folded/public" "$TRUSTED_SHA256"
```

### Fixed-base metadata multiplication

The split interface orders authorization, a 48-bit metadata scalar m, then adapter commitments. The constant term K[0] and metadata base K[2] belong to the circuit's fixed inner verification key. The optimized path computes K[0] + m K[2] in the circuit and uses this sum in place of K[0], dropping the corresponding scalar and base from the remaining multiscalar multiplication. The sum checked by Groth16 is unchanged. The second public scalar is bounded using 28, 16 and 4-bit components, with a 48-bit decomposition for the table lookup. The fixed base is checked for subgroup membership and non-infinity at compile time. Each two-bit window selects one of four constant points and uses complete addition. The generic verifier still checks all remaining scalars and proof subgroups. This implementation excludes Groth16 commitment extensions.

TestFold297 compares against native multiplication, including zero, the maximum, single bits, alternating bits, infinity, wrong outputs and overflow. All benchmark shapes use the same ten inner proofs and three extra fixtures. Each repeats the five recomputed-root controls and rejects six one-bit metadata changes even with tree rules disabled. Honest public roots must match the P2.9.6 split root. Trust the intended circuit key as well as the digest when verifying. The constraints do not prove local SGD or continuity between rounds.

### FFT experiment

The serial run order is folded, high, low, generic. Folded applies the optimization without padding. Generic reruns P2.9.6 split. High and low repeat the existing digest equality to reach exactly 262145 and 262144 constraints, respectively. These synthetic controls differ by one redundant equality. The script fails on a count mismatch. For the pinned gnark BW6-761 Groth16 backend, setup calls fft.NewDomain on the constraint count and the domain rounds up to a power of two. The summary reports this derived size.

Each process performs a solver ablation, a fresh outer setup and five verified proofs. Only proving is timed in the five samples. The first proof per shape is serialized and checked independently. Peak RSS includes compilation, solver controls and setup. The timing samples share one setup for each shape. Sequential runs are sensitive to host load and do not establish a universal speedup. The controls test the domain boundary, not an additional application workload.

<a id="p210"></a>

## P2.10 — State handoff across two rounds

Run from the repository root with the local TinyStories cache, CPU training environment and Go toolchain used in P2.9.2. Supply a new private directory. The public verifier has the same one-scalar interface as P2.9.4, with a new circuit key and a new expected digest.

```bash
bash experiments/curve_chain/state.sh "$ROOT" "$PRIVATE/state"
python experiments/curve_chain/state_summary.py "$PRIVATE/state"
bash experiments/curve_chain/verify_digest.sh "$PRIVATE/state/public" "$TRUSTED_SHA256"
```

The host replays eight mid5 rounds for seed 27601. It captures both adapters at each group training call in rounds 2 and 3, compares them to the preceding candidate and checks the replay hashes. Only the two complete width-64 rank-5 v_proj trees enter the proof. There are four groups of four simulated clients per round. Keep the raw data, private factors, intermediate node proofs and metadata private.

### Relation

Each BLS12-377 proof opens its declared starting adapter with the existing packed Poseidon2 commitment. Its authorization incorporates this commitment and a hash of a domain tag, a 32-bit round and the two original 128-bit plan limbs. It retains the original factor, ID, weight and radius binding. P2.9.6 split keys and P2.9.7 metadata arithmetic are used with newly compiled circuits. Compared with P2.9.7, the recursive verifier receives two additional scalars per node (start and round), plus a candidate commitment for each root. Both rounds share one group key and one root key.

The BW6-761 circuit verifies all ten subproofs, enforces the P2.9.5 tree rules in each round, checks slots against rounds 2 and 3, equates all four group starts to the respective round start and equates the round 2 output commitment to the round 3 start. The public digest commits to the resulting ordered authorizations. The host reconstructs the expected digest independently of the submitted node public vectors. Verification requires a trusted root and key, using the SHA-256 of the two-line GNU sha256sum manifest as in P2.9.4.

The experimental two-round budget caps the sum of all ten integer radii at floor(16 × 2^32 / 500). This deliberately reuses one round's allowance for the entire window. The sum bounds the sum of certified aggregation residual norms after normalization. It does not bound downstream training drift. The window control increases the first root radius to 90,000,000 while keeping each individual round within its allowance.

### Controls and scope

Nineteen independently verified subproofs include ten honest nodes and nine additional fixtures. The rollback fixture keeps the third round's terminal factors and substitutes the first round's output for the declared start of all five nodes. Mixed-start substitutes one such group. Replay and reverse use full honest trees in the wrong slots. For each control the host recomputes a new digest. A solver ablation retains the extended inner interface and all per-round aggregation rules but omits the handoff, round, start and window checks. It accepts those five adverse compositions and rejects the five previous within-tree controls. The complete circuit rejects all ten. No adverse proof under a trusted honest digest is implied.

Only the complete outer circuit is set up and proved three times. Independent verification uses the first proof. The reported peak includes both solver runs. The initial input capture is a host check. The circuit does not certify local SGD, out_proj, client provenance, or whether the terminal updates actually arose from the declared starts. Rejecting a previously accepted whole certificate requires a verifier tracking freshness outside this fixed window. Single-party experimental setups only.

<a id="p2101"></a>
## P2.10.1 — Monolithic and one-round certificates

From the repository root, use the same offline environment as P2.10 and a new private output path.

```bash
bash experiments/curve_chain/window.sh "$ROOT" "$PRIVATE/window"
python experiments/curve_chain/window_summary.py "$PRIVATE/window"
bash experiments/curve_chain/verify_window.sh "$PRIVATE/window/public" "$TRUSTED_SHA256"
```

The experiment replays seed 27601 on TinyStories-1M with 16 simulated clients. Round 1 supplies the initial state. From rounds 2–8 it uses 35 honest v_proj node proofs and nine control fixtures. Each comparison uses the same 2, 4 or 7 consecutive trees, beginning at round 2. For every tree the circuit checks five BLS12-377 proofs with fixed group and root keys, group positions, weights, output links, starting commitments, round labels and the P2.10 integer radius limit R. The total allowance is floor(nR/2) for n rounds. This preserves the original two-round cap and scales the allowance linearly for longer prefixes.

Both BW6-761 designs expose six field elements per proof. These are the first round number, start commitment, end commitment, radius sum and incoming and outgoing transcript digests. Each step hashes the domain, previous digest, round number and five ordered node authorizations with Poseidon2. The initial digest is zero. The private harness compares authorization, state and radius inputs with the reconstructed assignments before exporting the expected headers. The verifier pins all four verification keys and three prefix headers via a single trusted SHA-256 fingerprint. Obtain this value from the trusted run separately from the packet directory. The run script self-checks locally using the freshly generated pin.

The monolith enforces cross-round continuity and the total cap in circuit. The one-round verifier checks exact length, order, state and transcript handoffs, total budget and final header externally. A rollback packet is valid in isolation but fails the state check after round 2. Additional controls cover duplicate, skipped, swapped and missing rounds, trailing proof bytes and altered headers. The verifier script runs the complete comparison including controls, so retain the rollback packet. Whole-chain freshness still needs external state.

Timings are descriptive. Each span runs in a separate process with eight Go workers and a soft 6200 MiB Go memory limit. Setup is timed separately. Each distinct honest proof is generated once. Split proving time sums serial calls under one shared key, excluding the rollback. Peak RSS is the process high-water mark through proving, including setup, solver controls and preceding proofs. FFT sizes are derived from constraints plus seven public wires including the constant. Verification medians use 20 alternating pairs after warm-up with keys and packet bytes in memory, including proof decoding, public witness construction and split joins. Wire bytes count proofs and headers only. Split windows expose intermediate commitments and per-round budget consumption. These tests certify aggregation with declared starting states. They do not prove local SGD, out_proj or client provenance. Use experimental setups only. Keep all private witnesses outside the repository.

<a id="p2102"></a>
## P2.10.2 — Mixed windows under a memory budget

```bash
bash experiments/curve_chain/mixed.sh "$ROOT" "$PRIVATE/mixed"
python experiments/curve_chain/mixed_summary.py "$PRIVATE/mixed"
python experiments/curve_chain/test_mixed.py
bash experiments/curve_chain/verify_mixed.sh "$PRIVATE/mixed/public" "$TRUSTED_SHA256"
```

Use a fresh private directory and the P2.10.1 environment. The script recreates the inner fixtures. The initial benchmark reused P2.10.1 private inputs, keys and inner proofs and generated new outer keys. To verify an exported run, obtain the trusted fingerprint separately. It binds the five outer keys and the expected six-field header for the whole seven-round trajectory. Keep the public directory intact for the comparison verifier.

Five layouts cover rounds 2–8 in order. They are seven singles, 2+2+2+1, 4+2+1, 4+3 and 7. For each of the 13 distinct (span, offset) pairs we prove three times with one setup per span. The offset is relative to round 2. Each window starts from the preceding transcript digest reconstructed from the checked assignments. All layouts must match the same expected header, and every submitted proof is verified with the key for the scheduled span. This prevents substituting a valid shorter proof starting at the same round. A multi-round window additionally enforces its own floor(span × R / 2) cap. Thus other trajectories may admit only a subset of partitions. Every window here passes its local limit and the seven-round total passes the shared cap.

The benchmark sums serial Groth16 proving calls within a repetition, reusing observations for windows common to multiple layouts. It reports the median of three sums. It excludes training, common inner proofs, compilation, witness assembly, key loading and process switching. Verification covers all joins and proof decoding with in-memory keys and packet bytes. Thirty trials per layout rotate order and proof repetition. Wire sizes count the public headers and proofs. Peak memory uses the largest observed span-process high-water mark including setup and repeated proving. This approximates sequential workers that release their memory between spans. Keeping multiple keys resident may require more memory.

The offline selector filters five candidates by observed peak RSS, optionally multiplying memory by 1.1. These are simulated budgets, not OS limits. It minimizes first-draw proving time with wire bytes as a tie-break. Cold estimates add one measured setup per distinct span. The other two timing draws estimate regret relative to the fastest eligible layout on those draws. The memory profile uses all repetitions. These are same-trace timing checks, not held-out training seeds. The selector does not optimize verifier latency or search unmeasured partitions. P2.10.1 scope and setup limitations apply.

<a id="p2103"></a>
## P2.10.3 — Scheduling with a held-out TinyStories trajectory

Use the P2.10.2 environment. The third argument is the extracted P2.10.2 results directory for seed 27601 containing span{1,2,3,4,7}.log. Supply a new private work directory. The run script supports the original panel for seed 27603. The public comparison verifier requires a trusted SHA-256 fingerprint from the benchmark operator.

```bash
python experiments/curve_chain/test_schedule.py
bash experiments/curve_chain/sweep.sh "$ROOT" "$PRIVATE/sweep" "$CALIBRATION"
python experiments/curve_chain/sweep_summary.py "$PRIVATE/sweep"
bash experiments/curve_chain/verify_sweep.sh "$PRIVATE/sweep/public" "$TRUSTED_SHA256"
```

### Calibration and search

The estimator takes the median prove time across the available offsets and repeats for each known span and the maximum observed process RSS. For unseen spans 5 and 6 it fits constraints as an affine function of span. The FFT domain is the next power of two covering constraints plus seven wires. Nonnegative least squares on an intercept, constraints and domain × log2(domain) estimates proving time, setup and peak memory. The linear ablation drops the FFT feature. The single-sample control uses the first prove timing per known span. All calibration comes from the earlier seed. No new timing is used to select a layout.

A transition extends a prefix by a contiguous window only if predicted memory and certified radii fit. Every round, window and seven-round total follows P2.10.2 limits. Warm scheduling minimizes summed prove time. Cold scheduling also charges setup once per distinct span and tracks a bitmask of keys used. Equal costs prefer fewer packets then lexicographic order. The fixed baseline uses the same calibrated span costs on the five P2.10.2 layouts. All five are valid on this trajectory. Margin10 multiplies predicted RSS by 1.1. Memory budgets are retrospective filters, not enforced limits. Failed fits retain a null regret and are not counted as successful selections.

### Validation and limitations

For seed 27603 the harness creates 28 distinct outer proofs, one per interval, under seven span-specific keys. The verifier binds those keys and the complete expected header via the supplied fingerprint. It checks all 64 ordered partitions, rejects truncation and substitution for each, then times five verification passes per partition after warm-up. The summary reconciles the headers of every interval with its constituent rounds. It estimates the time of each partition by adding measured interval costs and memory by taking the maximum span-process RSS. It assumes sequential workers and excludes loading, training, witness generation and common inner costs. Timings share intervals, and the minimum of 64 sums is an optimistic in-sample reference. Offset effects and timing noise cannot be separated from a single sweep.

The rank probe exposes circuit types in an isolated build copy, compiles rank-4 and rank-8 inner circuits, generates corresponding inner keys and compiles outer spans 1, 3 and 6. Only rank 5 uses training witnesses and timed proofs. The P2.10.1 statement and experimental trust assumptions still apply. Keep private factors and assignments out of the public bundle.

<a id="p2104"></a>
## P2.10.4 — Matched rank-specific three-round proofs

From the repository root, use the same TinyStories CPU cache and environment as P2.10.3. Supply a new private path. The independent verifier needs only the public folder, the repository and Go dependencies, and the trusted SHA-256 fingerprint of the six-line manifest.

```bash
bash experiments/curve_chain/rank_run.sh "$ROOT" "$PRIVATE/ranks"
python experiments/curve_chain/rank_summary.py "$PRIVATE/ranks"
bash experiments/curve_chain/verify_rank.sh "$PRIVATE/ranks/public" "$TRUSTED_SHA256"
```

All runs use seed 27602 and four groups of four simulated clients on identical data draws. The first round starts at rank 4 and produces identical client updates. The host compresses the four groups and root to the target v_proj rank (4, 5 or 8). Rounds 2–4 train at that rank with two local steps per round. The jointly trained out_proj remains rank 4. Only v_proj aggregation and declared state handoffs for rounds 2–4 enter the proof. Each node uses a radius rounded upward to the existing integer grid. Each trajectory must pass the same per-round and three-round caps. The original plan context commits to the seed, rank, node, draw IDs, starting adapters, client updates, intermediate and final factors and scheduled radii. The harness constructs the assignments and authorized headers locally. For independent verification the expected headers and keys must be pinned by a trusted party. Neither training execution nor dataset provenance is proved.

The prover builds each rank in a temporary copy of the Go module to expose the existing rank-5 test helpers. Each rank has dedicated group, root and outer keys. Five extra inner proofs describe a stale round-3 starting state. Solver controls cover wrong openings, round changes, rollback, repeated and skipped rounds. The public comparison verifier checks every outer proof and rejects a substituted rank key and a substituted rank header for each rank.

The serial cost estimate adds 15 honest inner proving calls and the median of three randomized outer proving calls over that same witness. It excludes setup, training, compilation, witness creation, controls and I/O. Outer verification times include canonical proof decoding and public witness creation after warm-up with keys and packet bytes in memory. The verifier rotates rank order over 30 trials per rank. Inner verification times use the in-memory proof and witness directly. Proof bytes exclude the six-field public header and verification key. Peak RSS is the outer process high-water mark including setup and solver controls. The rank order was 5, 8, 4. The three draws do not measure training-seed variability. Keep private factors, plans, metadata and inner proofs outside the public export. Experimental single-party setups only.

<a id="p2105"></a>
## P2.10.5 — Heterogeneous client capacities with shared keys

Use the P2.10.4 CPU environment and a fresh private directory.

```bash
bash experiments/curve_chain/hetero_run.sh "$ROOT" "$PRIVATE/hetero"
python experiments/curve_chain/hetero_summary.py "$PRIVATE/hetero"
bash experiments/curve_chain/verify_hetero.sh "$PRIVATE/hetero/public" "$TRUSTED_SHA256"
```

Five policies assign ranks 4444, 8888, 4455, 4488 or 2458 to the ordered clients in each of four groups. All runs start from one shared round-1 candidate on the same TinyStories seed 27602. The host holds v_proj group and global outputs at rank 8 and out_proj at 4. In rounds 2–4 it projects the current global v_proj to the requested smaller rank by truncated SVD and Q16 rounding. Rank 8 receives the global factors directly. For each distinct rank the existing trainer computes a batch of independent client updates. The host takes each client's result only from its assigned rank. Extra batch work is excluded from proving metrics. The host verifies exact equality of each native and zero-extended product and checks integer residuals against the per-round and three-round limits.

The BLS12-377 group circuit uses four capacity-eight inputs. Two bits per client encode 2, 4, 5 or 8 in slot order, least significant pair first, in byte 15 of the big-endian 32-byte context. Other bytes retain 248 bits of the panel hash. The existing state and node hashes bind this byte to the outer transcript. The group circuit enforces zero A rows and B columns beyond the declared capacity. Root inputs must all have capacity eight. The five policies share one group key, one root key and one BW6-761 outer key. The independent verifier requires a trusted fingerprint over the outer key and the five expected headers in the documented order. A trusted run supplies it separately from the proof packets. Sharing a key does not allow exchanging these headers.

This certifies a representation with an upper bound on factor dimension. It does not establish exact mathematical rank, training at that rank, client provenance, local projection or local SGD. The common starting commitment refers to the pre-projection global adapter. The host builds the expected headers from its assignments. The authorized policy is enforced through these pins. Factors, raw training updates, private plans and inner packets stay outside the public export. These are single-party experimental setups.

For each policy, sum 15 honest inner proving calls and report the median of three outer draws on the same three-round witness. Outer draws rotate policy order. Thirty verification trials per policy include decoding and witness construction with keys and proof bytes in memory. Training, setup, witness preparation and controls are excluded from generation times. The shared circuit pays the capacity-eight cost even for smaller clients. P2.10.4 native-rank runs used different output ranks and trajectories. They cannot quantify a matched speedup here.

The control suite compares the original and extended relations after recomputing authorizations for invalid rank tags. It also mutates each side of a zero-padded pair separately for ranks 2, 4 and 5, preserving the product. Other controls splice a middle round from another panel and substitute each of the other four expected headers during verification.

<a id="p2106"></a>
## P2.10.6 — Native heterogeneous Gram versus shared padding

Run from the repository root with the same P2.10.5 dependencies and a fresh private path.

```bash
bash experiments/curve_chain/native_run.sh "$ROOT" "$PRIVATE/native"
python experiments/curve_chain/native_summary.py "$PRIVATE/native"
bash experiments/curve_chain/verify_hetero.sh "$PRIVATE/native/padded/public" "$PADDED_PIN"
bash experiments/curve_chain/verify_hetero.sh "$PRIVATE/native/native/public" "$NATIVE_PIN"
bash experiments/curve_chain/verify_hetero.sh "$PRIVATE/native/folded/public" "$FOLDED_PIN"
```

The comparison replays the five P2.10.5 client policies under seed 27602. For each of the 60 group nodes the host removes only zero tails and checks the public vector for exact equality against the shared padding circuit. The specialized witness has four differently sized factor pairs. Constants restore the capacity-eight commitment encoding. The hash of the declared rank byte is unchanged. With capacities fixed at compilation, the Gram calculation concatenates only active columns and rows. Its inner dimension K is eight plus the sum of the four ranks. Symmetry leaves K(K+1)/2 dot-product pairs. The 15 root proofs and three-round state commitments are shared.

The native run uses five specialized group setups, one per ordered tuple. One fixed menu of verification keys is compiled into a common outer circuit. The private selection is shared by all 12 group verifications in a proof. It cannot vary by round or group. The native control uses generic multiplication for group metadata because the selected base is variable. The folded variant derives a table of 24 triples of G1 multiples inside the circuit, once per selected key. Twelve group checks reuse the table to consume the 48-bit metadata in two-bit digits. The root retains fixed-base folding. All three outer designs expose the same six public fields, with different verification keys. Verify their fingerprints independently. Extending the menu needs a new outer setup. The experiment supports these five policies only.

Checks include wrong rank tags, incompatible group verification keys, switched-key mismatches, invalid indices, cross-policy splices and public-header swaps. On the first group in each round and policy an independent dense integer oracle computes the smallest integer radius covering the residual. Both solvers must accept that radius and reject one less with recomputed authorization. Pin trust, local projection and training limitations follow P2.10.5.

Timing uses eight Go workers. Padded groups run before native groups. Each node is proved once per mode and the common root cost is counted once per layout. Serial estimates sum group, root and median-of-three outer times. Compilation, setup, training and I/O are excluded. Each mode runs 30 independent-verifier timing trials per policy in memory. Setup totals include all provisioned keys. During the initial run, the native control setup overlapped compilation and solver checks, so its setup timing may be inflated. Treat time differences as descriptive on this host. Keep private assignments and the inner proofs out of the public results bundle.

<a id="p2107"></a>
## P2.10.7 — One group key at a fixed total rank

Use the P2.10.4 environment and an empty destination path. Keep the run directory private.

```bash
bash experiments/curve_chain/budget_run.sh "$ROOT" "$PRIVATE/budget"
python experiments/curve_chain/budget_summary.py "$PRIVATE/budget"
bash experiments/curve_chain/verify_budget.sh "$PRIVATE/budget/folded/public" "$FOLDED_PIN"
bash experiments/curve_chain/verify_budget.sh "$PRIVATE/budget/shared/public" "$SHARED_PIN"
```

The two verification commands require separately trusted SHA256 fingerprints over the outer key and ordered headers. The local runner computes these fingerprints from its own trusted setup and assignments. A verifier receiving packets from a third party must obtain the expected fingerprints independently.

The experiment reuses P2.10.5 training with seed 27602 and the ordered policies 2458, 4582, 8245, 4555 and 5554. Each policy repeats in four groups of four simulated clients through rounds 2–4. Only v_proj aggregation is certified. Every group has four unit weights, a total input capacity of 19 and output rank eight. The rank byte selects contiguous slices of the compact witness by prefix sum. Each component maps into exactly one active lane, with zeros outside each declared capacity. Adapter commitments use these expanded factors and the existing range checks. The error calculation takes all 19 compact lanes plus eight candidate lanes, giving 378 symmetric Gram pairs. This identity depends on unit weights, which the circuit enforces.

The folded baseline provisions five specialized group keys and selects one in the outer circuit. Shared uses one group key with fixed-base outer verification. The root proofs are reused. The padded group proofs serve as a third inner reference for public input equality. All three paths check the same radius boundary at the first group of every round against a dense integer oracle. The shared path also rotates rank tags and rehashes the authorization without changing the factors. The routing test checks every coordinate for each admissible tag using distinct sentinels. It also checks rejection of all tags exceeding or falling short of the budget. Only five policies undergo actual training and recursive proving.

The shared circuit permits changes of allocation within the budget. The trusted transcript pins the expected assignment at each node. Experiments here keep each allocation fixed. Other budgets require new circuits. Exact matrix rank, local training, client identity and projection remain outside the statement. Setup is single-party and experimental.

Use the P2.10.6 timing convention. Padded, specialized and shared group proofs run in that order, followed by folded and shared outer proofs. Each serial estimate sums twelve group times, three common root times and a median of three outer draws. The setup totals count one root, all group keys for that mode and one outer key. Compare timings descriptively. One sample per inner node and a fixed run order cannot establish a small speed difference. Export only public packets and timing logs, excluding inner proofs, plans and witnesses.

In the initial P2.10.7 run, compilation and default tests overlapped part of the padded reference and root setup. Compare the two primary modes using the same measured root cost.

<a id="p2108"></a>
## P2.10.8 — Switching rank allocations between rounds

Use the P2.10.4 CPU environment and a new private output directory.

```bash
bash experiments/curve_chain/dynamic_run.sh "$ROOT" "$PRIVATE/dynamic"
python experiments/curve_chain/dynamic_summary.py "$PRIVATE/dynamic"
bash experiments/curve_chain/verify_dynamic.sh "$PRIVATE/dynamic/shared/public" "$TRUSTED_PIN"
```

Each four-digit string gives the rank capacities for the four ordered client slots in every group. Read a directory name as three consecutive allocations.

| Schedule | Round 2 | Round 3 | Round 4 |
|---|---|---|---|
| Static | 2458 | 2458 | 2458 |
| Rotate | 2458 | 4582 | 8245 |
| Return | 2458 | 4582 | 2458 |
| Change composition | 2458 | 4555 | 5554 |
| Late change | 2458 | 2458 | 4555 |

All trajectories share the round-1 warm start, seed 27602, data draws and first allocation. The host projects the current global adapter to the requested dimensions before local training. Each group uses unit weights and total rank 19. The global v_proj output rank stays at eight. The audit checks equal model hashes for common schedule prefixes, all state handoffs, the 60 rank bytes against the requested capacities, the integer residual bounds and the three-round budget. Each shared group proof is checked against the public vector from a separate padded run. The independent dense boundary check covers the first group of each round in each trajectory. Negative controls include rehashed tags on the first group of each trajectory, incompatible keys, replacing a middle-round group proof while retaining its original row and exchanging public headers.

The run generates a fresh P2.10.7 group key pair, a root pair and a three-round outer pair, each once across the five trajectories. The separate padded group key is only a reference and is excluded from reported setup totals. This tests key reuse within the run. Witnesses are replayed after training. The single-party setup, trusted pin, serial timing and statement limits of P2.10.7 apply. The verifier needs an independently trusted fingerprint over the expected headers and outer key. The rank schedule is predetermined and bound through the authenticated transcript. Local SGD, SVD, policy selection, held-out loss and out_proj are outside the proof. The first run overlapped reference setup with training. Public evidence may include only the shared/public directory and audit logs. Keep inner packets, plans and private factors out of the export.

<a id="p2109"></a>
## P2.10.9 — Signal-based allocation at fixed capacity

Use the P2.10.4 environment. The runner needs a fresh private directory.

```bash
bash experiments/curve_chain/adaptive_run.sh "$ROOT" "$PRIVATE/adaptive"
python experiments/curve_chain/adaptive_summary.py "$PRIVATE/adaptive"
bash experiments/curve_chain/verify_adaptive.sh "$PRIVATE/adaptive/shared/public" "$TRUSTED_PIN"
```

The experiment uses three adapter initializations (27602, 27603 and 27604), the same training windows and the same 128 held-out windows. Each seed starts from a shared round-1 warmup within that seed. Each of the four groups independently picks a tuple in rounds 2–4. All 28 feasible ordered tuples use ranks from {2,4,5,8} and sum to 19. The group output rank is eight. Quality comparisons use paired final held-out NLL differences with lower values preferred.

| Strategy | Rule |
|---|---|
| fixed | Assign 2458 in slot order |
| balanced | Assign 4555 in slot order |
| random | Uniform draw over feasible ordered tuples per group, seeded by initialization and round |
| gradient | Maximize the sum of assigned ranks times client gradient Frobenius norms |
| spectral | Maximize the sum of squared singular values retained at each assigned rank |

Before local SGD, both signal-based strategies evaluate the current global rank-eight adapter on the first training window of the round for each client. They compute the dense v_proj weight gradient as the transpose of the input activation matrix times the output gradient. Selection enumerates the 28 tuples in lexicographic order with first-maximum tie breaking. The probe makes no parameter update and uses no validation data. Standard two-step training reuses that first window after projecting to the selected rank. This adds a forward and backward pass per client. Selection time includes this probe and excludes training and proving. The initial run overlapped CPU training for the three initializations and part of the padded reference. Do not use those timings as isolated microbenchmarks.

Only the primary seed 27602 has recursive proofs. The two additional seeds serve as training replications. The shared circuit and independent verifier follow P2.10.8. The host compares the committed rank byte against all twelve group allocations per strategy. The verifier needs trusted pins for the expected headers. A changed schedule changes the statement. The circuit certifies the v_proj aggregation error and capacity constraints. It does not validate gradient collection, the selector's optimality, the privacy of allocation metadata, local training or NLL. Timing excludes setup, selection, training and witness preparation. Report only the allocation and timing logs, summary and shared/public packets. Keep probes and private assignments local.

<a id="p21010"></a>
## P2.10.10 — Client assignment ablation at fixed rank composition

Use the P2.10.4 CPU environment, a fresh private directory and an independently trusted pin for the expected outer key and headers.

```bash
bash experiments/curve_chain/ablation_run.sh "$ROOT" "$PRIVATE/ablation"
python experiments/curve_chain/ablation_summary.py "$PRIVATE/ablation"
bash experiments/curve_chain/verify_ablation.sh "$PRIVATE/ablation/shared/public" "$TRUSTED_PIN"
```

Run the P2.10.9 spectral policy first on each initialization. Keep its selected multiset at each of the 12 group decisions. The shuffle and reverse trajectories each train from their own preceding states while replaying that reference composition. The reverse control minimizes retained energy on the spectral reference probes over permutations of the same multiset. It does not recompute priorities on its own trajectory. No validation loss enters selection.

| Arm | Allocation | Trajectories per initialization |
|---|---|---:|
| spectral | Maximize retained squared singular values | 1 |
| shuffle | Permute the reference multiset uniformly | 4 |
| reverse | Minimize reference retained energy at that composition | 1 |
| balanced_random | Uniformly permute 4555 | 4 |
| fixed | Assign 2458 in slot order | 1 |
| mixed_random | Uniformly permute 2458, added after the initial five-arm comparison | 4 |

Shuffle, balanced_random and mixed_random apply matching random permutations to sorted ranks. A random assignment may equal the original. The three initialization seeds share data and held-out windows. Average random repetitions within seed first, then compare paired NLL differences across the three seeds. The 45 trajectories are not independent replications. The steps in the summary are descriptive differences between adjacent arms. No attribution of statistical significance is intended.

Only seed 27602 and the first five arms enter the recursive proof experiment. Randomized arms use repetition zero, chosen in advance. The P2.10.9 statement, trust assumptions and timing convention apply. The proof covers v_proj aggregation and capacity bounds. The evaluator checks schedule tags against the host log. Probe collection and selector optimality are unproved. The initial run overlapped training with the padded reference, so reference timings are not benchmarks. Archive only replay.log and mix.log for each seed, inner.log, budget.log, shared/outer.log, shared/verify.log, shared/public and summary.json.

<a id="p21011"></a>
## P2.10.11 — Variable total rank with a fixed outer verification key

Use the P2.10.4 environment and a new private destination. Independently authenticate both fingerprints over the corresponding outer key and ordered headers.

```bash
bash experiments/curve_chain/bucket_run.sh "$ROOT" "$PRIVATE/buckets"
python experiments/curve_chain/bucket_summary.py "$PRIVATE/buckets"
bash experiments/curve_chain/verify_bucket.sh "$PRIVATE/buckets/padded/public" "$PADDED_PIN"
bash experiments/curve_chain/verify_bucket.sh "$PRIVATE/buckets/bucket/public" "$BUCKET_PIN"
```

The TinyStories run uses seed 27602, four groups of four simulated clients, and three rounds after a shared warm start. The six fixed policies are 2222, 2444, 4444, 2458, 4488 and 8888. A seventh trajectory uses 2222, 2458 and 8888 in that order. Each round has a common allocation across groups. The output rank remains eight. The circuit covers v_proj aggregation, the error bounds and state handoffs. Client training and policy selection remain outside the proof.

| Host routing by total rank | Ordered tuples | Group circuit | Gram dimension |
|---|---:|---|---:|
| 8–16 | 78 | Compact capacity 16 | 24 |
| 17–24 | 147 | Compact capacity 24 | 32 |
| 25–32 | 31 | Existing padded verifier | 40 |

Totals need not be attainable at every integer. The two compact circuits constrain the sum of authenticated slot ranks to their interval. A cumulative equality mask forces all unused rows and columns to zero. Every committed digit is a signed-range-checked packed factor or zero, selected by the unique prefix offsets. The candidate keeps its original checks. The two compact circuits use unit client weights. The third key remains a universal padded fallback valid even at low total ranks. The prover can use this fallback without violating the statement. The cheapest routing is not certified.

The outer circuit embeds three group verification keys, with a separate private choice in each round. Four groups share the selected key and a constrained table of multiples in that round. The root key stays fixed. One outer setup handles all seven trajectories. Changing the menu requires a new outer setup. The control uses the original single padded group key. Their outer public statements must match byte for byte, with separately pinned keys. These are single-party experimental setups.

The route test exhausts 256 tags for each compact capacity and probes nonzero A and B tails and an oversized active digit. For 68 compact group nodes, check identical public inputs, compare the dense integer boundary on the first group of each eligible round, verify both proofs, and reject the compact proof with an incompatible padded key. Prove each pair in alternating order. The extra padded setup is for timing only and replaces the original padded setup time in both estimates. The fallback groups and roots use common measurements. The initial reference build overlapped training and tests, so only the separate paired run measures compact group savings. The outer controls cover wrong indices, out-of-range choices, swapped proofs and mismatched public headers.

Serial estimates sum group times, common roots and the median of three outer draws. They exclude training, compilation, setup, serialization and witness preparation. The two outer modes run sequentially. Each group is timed once per mode and small differences should be treated as descriptive. Keep all plans, factors, inner packets and group keys private. Export only the audit logs, summary and two outer public directories.

<a id="p21012"></a>
## P2.10.12 — Open the common starting adapter once per round

Use the P2.10.4 CPU environment and a new private destination. Authenticate each expected outer key and ordered headers independently of the supplied proofs.

```bash
bash experiments/curve_chain/open_run.sh "$ROOT" "$PRIVATE/open"
python experiments/curve_chain/open_summary.py "$PRIVATE/open/trial"
bash experiments/curve_chain/verify_open.sh "$PRIVATE/open/trial/full/public" "$FULL_PIN"
bash experiments/curve_chain/verify_open.sh "$PRIVATE/open/trial/shared/public" "$SHARED_PIN"
```

Both arms use the same capacity-11 packed group factors, Q16 commitment encoding, authenticated rank tags, unit weights, rank-eight outputs and symmetric Gram computation. The four weight equalities let the compiler use a constant candidate coefficient of −4. The capacity admits nine ordered tuples, namely 2222 and the permutations of 2224 or 2225. Routing tests exhaust every byte. The seed 27602 TinyStories run uses 2222, 2224, 5222 and a trajectory switching from 2222 to 2422 to 2252 in rounds 2–4. Each has four groups of four clients. Only v_proj aggregation is certified.

The full arm proves knowledge of the opening of Start five times per frame. In the shared arm each leaf still authenticates its Start and round in its node relation, while only the root proves knowledge of the initial factors. The outer circuit checks the same Start for every group and the root, with the preceding output or pinned initial state as the expected value. This gives a common opening at the composed level under the original binding and proof assumptions. **The standalone shared leaf does not establish knowledge of the starting adapter.** Use it only with the checked root and outer circuit. Neither arm proves independent client possession, local training or policy optimality.

Each pair has identical public inputs and alternates proof generation order. Verify both proofs, reject swapped keys and compare the minimum dense integer radius with both solvers at and immediately below the boundary. For each trajectory a genuine additional round-3 leaf proof binds the round-2 start instead. The independent leaf accepts it. The full relation with the original initial factors rejects it. Replace the row, proof and anchor together and recompute the outer transcript. The shared outer solver must reject that splice. Check cross-panel substitutions, header swaps and three randomized proofs per panel. Use a separate single-party experimental setup per arm, sharing one root key.

The diagnostic build in open_profile.py uses a disposable copy of the pinned gnark R1CS builder. It reads counts at intermediate stages while allowing unfinished wires. It never creates keys or proofs. The audit requires identical final shape to the normal build, where all wires are checked. The extra shape sweep compiles templates using a zero-extended 2222 fixture. It provides counts only. Setup and proving use the actual policies. The reported FFT sizes are derived from the constraint and public input counts. The full and shared comparison measures the combined change in constraints, witness size and FFT domain, so it does not isolate the timing effect of the FFT alone.

Serial cost sums twelve leaf calls, three common root calls and the median of three outer proofs per trajectory. Exclude setup, training, witnesses, controls and I/O. The outer modes run sequentially. Timings are descriptive on this host. Public exports contain logs, summary and both outer public directories. Keep private factors, plans and intermediate packets local.

<a id="p21013"></a>
## P2.10.13 — Batched signed range checks and their recursive cost

Use the P2.10.4 CPU environment and a new private destination. Authenticate both outer keys and the expected ordered headers independently of the proof sender.

```bash
bash experiments/curve_chain/range_run.sh "$ROOT" "$PRIVATE/range"
python experiments/curve_chain/range_summary.py "$PRIVATE/range"
bash experiments/curve_chain/verify_range.sh "$PRIVATE/range/full/public" "$BITS_PIN"
bash experiments/curve_chain/verify_range.sh "$PRIVATE/range/shared/public" "$BATCH_PIN"
```

Both groups use the P2.10.12 common opening at the root. For compatibility with the paired harness, full denotes explicit bit decomposition and shared denotes the batched check. The capacity is 16, the output rank is eight and the group contains four unit-weight clients. The paired run covers 2222, 2444, 4444 and the schedule 2222 → 2444 → 4444 after a shared warmup. The seed is 27602. Both circuits commit to the same padded Q16 tensors and prove the same v_proj error bound. Local training and rank selection are outside the statement. The shared opening requires verification of the root and the complete linked outer statement.

Each packed factor digit and each candidate digit is shifted by 2^31 and checked in the unsigned 32-bit interval. The batch arm uses the pinned gnark rangecheck implementation with eight-bit limbs and a single commitment. The reference uses signed bit decomposition. The existing one-hot prefix routing and tail checks remain. The additional commitment wire follows the public inputs. Fixed-base metadata folding is permitted only if no public scalar is included in its commitment transcript. Recursive verification retains the commitment opening, hash and subgroup checks. The root keeps its original verification key structure.

Signed boundary tests generate and verify proofs at both endpoints separately for client A, client B, candidate A and candidate B. Both adjacent out-of-range values must fail for every slot. The alternate-start control uses a valid leaf proof with a mismatched state. A separate negative control exchanges only the commitment knowledge proof between two leaves. Other controls cover cross-trajectory splices, public header swaps, incompatible keys, public input equality and the dense integer radius boundary. The domain sweep at capacities 11, exact 19 and 24 is compile-only. Its bit reference at exact 19 retains the legacy expanded-digit range checks. Only capacity 16 has paired proving measurements in this experiment.

The group proofs alternate proving order across 48 matched nodes. Serial estimates use twelve group calls, three common roots and the median of three outer draws. The batch outer arm runs before the bit arm. Setup is single-party and experimental. Training, setup, serialization, witness construction and controls are excluded from proving time. Check both levels before selecting a mode. A smaller group FFT domain may coincide with a larger outer domain. Export only logs, summary and outer public directories. Keep private assignments, factors and inner packets local.

<a id="p21014"></a>
## P2.10.14 — Static mixed range checks under an outer FFT budget

Use the same environment and private output policy as P2.10.13.

```bash
bash experiments/curve_chain/hybrid_run.sh "$ROOT" "$PRIVATE/hybrid"
python experiments/curve_chain/hybrid_summary.py "$PRIVATE/hybrid" --select
python experiments/curve_chain/hybrid_summary.py "$PRIVATE/hybrid"
bash experiments/curve_chain/verify_range.sh "$PRIVATE/hybrid/hybrid/public" "$TRUSTED_HYBRID_PIN"
```

Compile 13 layouts using fresh inner verification keys. In each layout, the batch slots form a prefix of the fixed permutation in hybrid_summary.py. The order spans rounds and balances the inner proving order at four slots. The selector reads only the sweep logs and chooses the largest count retaining the all-bit FFT domain. Each count represents one layout. This sweep does not search permutations or optimize measured times. The outer circuit fixes both the key and the commitment arity at each position. The prover cannot change the layout for a trajectory.

Run full (bits), hybrid and shared (batch) in that order. The three arms reuse matched inner calls and common roots. Hybrid setup includes both group keys. Compare each trajectory's group saving against its extra median outer cost. Positive net saving means faster than bits. The median paired saving can differ from the difference of arm medians. Serial times exclude setup, compilation, training and verification. The three outer repetitions measure timing variability on one witness. A single seed and fixed arm order cannot establish a stable speedup.

Extract a public results archive to rerun the summary without training. To verify cryptographically, rerun verify_range.sh for each mode with its own independently trusted pin. The pins generated during the run check consistency only. Do not distribute private working directories or reuse this experimental single-party setup in production.

For timing sensitivity, observed_net_range_s spans all nine combinations of the three observed outer draws in each arm against the bit reference, holding the inner measurements fixed. This is a descriptive range, not a confidence interval.

<a id="p21015"></a>
## P2.10.15 — Balanced interleaved outer proofs

Use the P2.10.14 CPU environment, seed 27602, four paths and the same fixed four batch slots. Run from the repository root in a fresh private destination.

```bash
bash experiments/curve_chain/interleave_run.sh "$ROOT" "$PRIVATE/interleave"
python experiments/curve_chain/interleave_summary.py "$PRIVATE/interleave"
bash experiments/curve_chain/verify_range.sh "$PRIVATE/interleave/hybrid/public" "$TRUSTED_HYBRID_PIN"
```

Repeat the last command with each arm's public directory and its independently trusted pin. Only release the logs, schedule, summary and three public subdirectories. The summary accepts an extracted archive. The independent verifier checks the proofs themselves. Setup is experimental and single-party.

Seed 21015 determines twelve shuffled blocks. Each block proves the same trajectory under all three arms. Each trajectory sees each arm once in every position. Each permutation occurs twice overall. All three circuits and proving keys remain resident in one process. Setup runs in fixed order before timing. Memory pressure can differ from P2.10.14. A single call per inner variant per node is reused across outer draws. Serial estimates include group calls, common roots and one outer proof. They exclude training, setup, compilation, serialization and verification.

The primary reduction is one minus the ratio of medians across four paths, each using the median of three outer draws. Positive means faster than bits. The exact empirical path bootstrap enumerates all 256 ordered resamples. A nested percentile bootstrap also resamples matched outer draws within each sampled path (20,000 iterations). Both intervals condition on observed inner times and one training seed. Shared warmup and workload limit independence. The two-sided sign-flip diagnostic enumerates 16 signs on four path mean differences under a symmetry assumption. Its smallest possible p-value is 0.125. Treat all three as descriptive sensitivity checks.

Amortization assumes a uniform workload mix, reuse of all relevant keys and one initial setup per deployment. Hybrid requires both group keys. Divide the measured extra setup by mean paired saving and take the first integer window count with positive cumulative saving. A null count indicates no positive steady-state saving. Setup itself is measured once per key.

<a id="p21016"></a>
## P2.10.16 — Recursive verification cost by operation

Use the CPU environment and private destination conventions from P2.10.15. Run from the repository root.

```bash
bash experiments/curve_chain/recursion_run.sh "$ROOT" "$PRIVATE/recursion"
python experiments/curve_chain/recursion_summary.py "$PRIVATE/recursion"
```

The standard inner prover generates fresh keys and matched proofs for four TinyStories paths. The outer probe compiles the same static prefixes as P2.10.14 for 0, 1, 4, 5 and 12 batch positions. It uses a temporary gnark v0.16.5 copy and Go overlays. No module cache or production verifier changes are needed. Compare the SHA-256 of each serialized constraint system before and after adding read-only counters. Digests depend on the inner keys and are only compared within a run.

Subtract corresponding stages of each of 15 verification calls from the zero-batch reference. Require the same increment at each selected position, no change elsewhere and an invariant residual outside those calls, including deferred constraints. The hash stage includes input absorption, digest computation and truncation. Miller loop counts include line operations. The 524288-point domain allows 524281 constraints after accounting for seven public wires including the constant.

A separate solver-only overlay reuses the same 248 low bits of the canonical hash decomposition in the scalar conversion. It retains the commitment verification and subgroup checks. At 4, 5 and 12 slots test the four real assignments plus alternate-start, wrong-opening and cross-panel controls. The probe exits before outer setup. No outer proof latency or formal security result follows from these checks.

Export only replay.log, pair.log, clean*.log, profile*.log, reuse*.log, detail5.log, control5.log and summary.json. The summary can be recomputed from those files. The logs do not enable independent cryptographic verification. Keep inner proofs and assignments private. Ignore inner timings for profiling runs that overlap compilation.

<a id="p21017"></a>
## P2.10.17 — Shared frame MSM and short hash bits

Use the P2.10.15 environment and a fresh private directory. The build uses a disposable copy of gnark v0.16.5 and the P2.10.16 digest patch. The independent verifier builds from the unmodified dependency.

```bash
bash experiments/curve_chain/msm_run.sh "$ROOT" "$PRIVATE/msm"
python experiments/curve_chain/msm_summary.py "$PRIVATE/msm"
bash experiments/curve_chain/verify_range.sh "$PRIVATE/msm/combined/public" "$TRUSTED_COMBINED_PIN"
```

Repeat verification for baseline and eight using their respective independently trusted pins. The six public elements are unchanged. As before, only the linked aggregation statement is proved. The setup is experimental. Export only the replay and pair logs, compile logs, per-arm outer and verify logs, public directories and summary. Keep inner assignments and proofs private.

After metadata folding, the leaf public inputs are authorization, output, start and round. The last two equal the previous endpoint and the window's first round plus the frame index. Their equalities remain enforced at all five nodes. Decompose these two values once per frame and check both against the inner modulus. For each fixed leaf key used in that frame, compute the corresponding two-term MSM once and add the result to each metadata-adjusted constant via complete addition. The root uses the shared scalars with its own bases. The private-only commitment scalar stays last. Static masks permit exactly one key per commitment arity. This cache cannot be used with arbitrary menus. The short hash path consumes the same 248 constrained low bits. Pairing, subgroup and commitment checks remain in the verifier.

Measure four compile variants at five batch positions and sweep the original 13 prefixes with both changes enabled. The summary checks the fitted count across these prefixes, accounting for the extra key in a mixed frame. No arbitrary mask search is implied. Prove in fixed order with both changes at five slots, the reference at five slots, then both changes at eight. Compare the first two arms on identical inner proofs. The eight-slot arm changes which inner proofs are consumed. Each arm uses four paths, three outer draws per path and separate keys. Report the median of 12 outer prover calls per arm. These timings exclude setup, training and inner work. They are sensitive to order and host load. The default runner executes sequentially and inner timings are excluded even if the compile sweep overlaps inner proving.

<a id="p21018"></a>
## P2.10.18 — Three-round placement under a fixed constraint model

Use the P2.10.17 environment and fresh private storage. Run from the root.

```bash
bash experiments/curve_chain/route_run.sh "$ROOT" "$PRIVATE/routes"
python experiments/curve_chain/route_summary.py "$PRIVATE/routes"
bash experiments/curve_chain/verify_range.sh "$PRIVATE/routes/hybrid/public" "$TRUSTED_HYBRID_PIN"
```

Repeat verification with the trusted pin and directory for each arm. The full arm uses bits only, hybrid uses 4/4/0 batch slots, spread uses 3/3/2 and shared uses 4/4/4. The masks are static. All arms reuse start and round MSM terms per frame and key. All use the same build with short hash bits. At zero batch slots there is no commitment opening control. The alternate start uses a valid bit proof there. The remaining arms use a genuine batch proof for the same negative control.

Before timing, predict 417423 + 11740 B + 2145 M constraints with B batch slots and M frames using both keys. The two eight-slot arms differ by three mixed frames. Only these layouts and this specific configuration are tested. The verifier must authenticate the outer key and ordered public statements. Setup is single-party and experimental.

Use seed 21018 to randomize treatment labels and block order for a four-arm Williams design. Each position and each ordered adjacent treatment pair occurs three times across 12 blocks. All four outer provers remain resident. The runner measures each leaf variant once per node in alternating order and each common root once. Serial proof estimates sum selected inner times, root times and the trajectory median of three outer calls. They exclude training, witness generation, key setup, serialization and verification. Different layouts select different subsets of measured leaf calls. Setup accounting includes each key used by that arm once. Setup itself runs in fixed order.

See P2.10.15 for the paired bootstrap and sign-flip diagnostics. All measurements share one training seed, four related trajectories and the same inner calls. These are conditional sensitivity checks. Export only replay.log, pair.log, signed.log, shapes.log, schedule.txt, joint.log, summary.json, the four verify.log files and outer public directories.

<a id="p21019"></a>
## P2.10.19 — Scaling and adjacent FFT domains

Use the P2.10.17 CPU environment and new private storage. The complete runner executes sequentially. The compile-only stages may overlap the setup of the calibration keys after those verification keys have been written. Run the five-seed timed panel in isolation.

```bash
bash experiments/curve_chain/generalize_run.sh "$ROOT" "$PRIVATE/scale19"
python experiments/curve_chain/generalize_summary.py "$PRIVATE/scale19"
bash experiments/curve_chain/generalize_verify.sh "$PRIVATE/scale19/seeds/8/public" "$TRUSTED_PIN_8"
bash experiments/curve_chain/generalize_verify.sh "$PRIVATE/scale19/seeds/9/public" "$TRUSTED_PIN_9"
```

Keep the axes separate.

* The core grid compiles a direct homogeneous Gram aggregation relation over BLS12-377, with equal input and output rank. Sweep 4 clients at widths 64/128/256 and ranks 2/4/8/16. Separately vary clients up to 64 at width 64 and rank 2. This excludes tree linking, routing and recursive verification.
* The fanout microbenchmark verifies 2/4/8/16 bit-key group proofs in one frame with public authorization, metadata and output per group. It omits group routing, the root and window checks. Fit slopes from 2 and 4 and validate on 8 and 16. These are compiled subcircuits, without simulated additional clients.
* The full window retains the original four groups and root. Each digit of a layout counts batch slots in that frame. Fit the all-bit per-frame cost from spans 2 and 3 separately with and without shared MSM. Include three final equalities and 33 more constraints for a multi-frame budget. Reuse P2.10.17 batch and mixed-frame increments. The mixed-frame surcharge only applies with MSM sharing. Inspect all residuals. Windows beyond three frames are compile-only.
* The timed experiment runs 16 simulated clients at width 64, seed 27602 through 27606, shared data draws, one warmup and three linked rounds with 2222, 2444 and 4444. Vary initialization only. Two resident outer provers alternate first position across 15 paired draws. The two layouts use the original prefix order, with 8 or 9 batch slots. Setup runs once per arm. Serial estimates sum selected inner times (one measurement per variant per leaf), three common roots and each seed's median outer call. Report the median across seeds. Exclude setup, training, witness preparation, serialization and verification. The statement covers the linked v_proj aggregation relation. Verify public keys and headers against independently trusted pins. Use experimental single-party setups only for measurement.

Export only the logs named in generalize_summary.py, summary.json and the two outer public directories. All private witnesses and inner packets stay local.
