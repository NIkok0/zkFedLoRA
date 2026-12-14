# Two-level LoRA aggregation feasibility (P2.7.5)

## Relation and limits

Each client contributes a Q16 factor product X. A group of g clients publishes a digest of its low-rank mean candidate Y. A leaf proves the squared Frobenius norm of sum(X) − gY is at most its radius squared. The root proves the same relation for sum(gY) − NZ using the group sizes as weights and N as total weight. Adding the signed residuals cancels all intermediate terms. The external verifier requires the square of the sum of nonnegative integer radii to fit the authorized SSE threshold. This is a sufficient condition. Using unit weights at the root without rescaling the radius would break this calculation.

The numerical screen uses ceil(sqrt(SSE)) per node via exact integer arithmetic. Its acceptance indicates feasibility with these radii. Public node budgets can reveal information about residual magnitude. The CSVs deliberately include exact errors as research diagnostics on public data. A deployment would need an explicit disclosure policy. All budgets use floor((N × 65536²)² / 500²). SVD and Q16 rounding propose candidates only. Signed matrix products and residuals fit int64 under the checked data bounds. Squared sums use Python integers.

## Inputs

- **archive.csv** replays four-client TinyStories-1M updates from two projections in eight archived rounds. Plan hashes match the previous block Gram archive, candidates match saved JSON, and direct SSE matches the published round logs. All three pairings, three intermediate rank policies and two final-candidate policies produce 288 rows. Partner denotes the zero-based partner of client zero. Fixed mode holds the original output constant. Recomputed mode performs another SVD on the weighted group candidates. No local proof re-audit.
- **cohorts.csv** uses 384 simulated clients in six single-round cohorts. The 768 non-held-out windows from the existing manifest form ordered pairs of consecutive windows per original draw and client, shuffled as pairs with seed 275. Each simulated client starts from its cohort's common initialization, trains both final-layer projections for two local steps, and contributes once to the 64-client pool. The 8/16/32 prefixes reuse pool members. Different group sizes and ranks also reuse inputs. These are paired evaluations, not independent population draws. Input rank is 4. The output rank is 4 for out_proj and 5 for v_proj. Groups have size 2/4/8/16 with at least two groups. Intermediate ranks are 4, 5 and 8. **manifest.csv** records cohort input hashes.
- **quality.csv** evaluates both projections together on the original 128 held-out windows, including candidates that fail the sufficient bound. Archive evaluation uses pairing 1 and intermediate rank equal to input rank. Cohort evaluation uses group size 4 for N up to 16 and 8 otherwise. Delta is hierarchical minus flat mean negative log likelihood. These are one-step substitutions with no feedback into later rounds.
- **summary.csv** separates true feasibility, certification and false rejection. The same flat baseline is repeated within matched configurations. **budgets.csv** screens N=64, g=8. Fixed radii are 60 million per node. Grid B rounds each required radius up to a multiple of floor(sqrt(threshold)/B). This exploratory screen uses observed residuals and has no separate validation split.

## Cost and proofs

**counts.csv** contains actual full R1CS compilations using the public V1 Dense/Gram selector. **costs.csv** adds the counts for N/g leaves and one root. Comparisons use the same final rank. Only supported transitions are included. This excludes orchestration, digest transport and external checks. The largest circuit is a size proxy, not a memory or timing measurement.

The Go pilot uses seed 27500 with N=64 and g=8, intermediate rank 4. Each projection uses eight leaf proofs and one root proof. The same group digest must appear as the leaf output and root input. The test harness supplies trusted client digests, candidate digest, local setup keys and threshold. This is an in-memory composition test with new setup, not a recursive proof, deployed verifier, or proof of client training. The out_proj test uses fixed radii. The v_proj test uses 64 grid units and a rank-5 root candidate. **nodes.csv** contains public candidate hashes, budgets and sizes. Negative tests change the budget, node radius, intermediate digest, client digest, final digest, proof order and root presence. Only raw proof bytes are counted.

## Replay

From the repository root, activate the existing CPU training environment with PyTorch, Transformers and NumPy. Run `bash experiments/hierarchical/replay.sh /absolute/archive/root` with the original private p24 archive and tiny-stories-1m model directory under the root. Requires the proof module Go toolchain. The private working directory is removed on exit. To check only the committed tables, run `python report.py && python -m unittest test_results` inside this directory using Python 3.10+.

## Findings

On the 156 larger-cohort cases per intermediate rank, all final candidates were feasible. The integer triangle bound rejected 13 at rank 4, one at rank 5 and none at rank 8. At N=64 and g=8, intermediate rank 4, the fixed pilot allocation covered 9/12 cases, versus 12/12 on a 64-unit grid. The two actual proof trees cover one cohort only.

For the rank-4 output pilot, the largest node shrank from 3,140,776 to 373,227 constraints (88.12% reduction) while total constraints rose to 3,359,043 (+6.95%). For rank-5 output, the corresponding counts were 3,152,508, 385,636 and 3,371,452. Nine proofs occupy 1,476 raw bytes per layer. No tested count configuration reduced total constraints. The current evidence supports a smaller per-worker circuit at added total cost. No distributed speedup or peak RSS saving was measured.
