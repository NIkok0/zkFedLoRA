# zkFedLoRA: Verifiable Federated LoRA Aggregation with Dual Error Bounds

*Markdown snapshot · [Current LaTeX manuscript](main.tex) · [PDF](zkFedLoRA.pdf) · [Evidence and data sources](writing/evidence.md) · [Outline in Chinese](writing/outline.md)*

## Abstract

Even when a server correctly aggregates low-rank client updates, the rank of their mean may exceed the adapter budget. How can a recipient check what was lost when the server compressed that matrix? We present zkFedLoRA, a protocol for verifying two properties of a released adapter. Its product must approximate the mean of the committed client products in Frobenius norm and under a calibrated input metric. We characterize rank feasibility in real arithmetic, then check the quantized release with two integer inequalities. We implement two equivalent Groth16 circuits. One forms the residual explicitly. The other shares a Gram matrix between the tests. On 12 TinyStories-1M trajectories, a joint rank-eight search met both bounds of 1/500 in 47 of 48 rounds. Increasing the rank of one projection to nine resolved the remaining round. All 96 projection proofs verified during replay, with a mean first verification time of 3.35 ms. With two clients and rank two, the shared circuit sped up proof generation by 1.54× to 4.27× across three widths of a byte-level Transformer. At width 64 and rank eight, the direct circuit was faster with 11 and 16 clients. The proofs certify layerwise approximation under an authorized metric. We evaluate prediction quality separately.

## 1. Introduction

An adapter can pass every check on how a server aggregated client updates and still discard the entire update. Consider two clients fine-tuning the same frozen layer with low-rank adaptation (LoRA) [1]. One submits factors $(b,a^\top)$ and the other $(-b,-a^\top)$, where $a$ and $b$ are coordinate vectors. Both request the same change $ba^\top$. A server that faithfully averages each factor returns zero. The discrepancy is a property of the aggregation rule [2, 3]. It arises even with honest participants, exact arithmetic, and enough rank to represent the desired update.

Averaging the products fixes this example. It creates a second problem when clients agree on the layer but update different directions. Two rank-one changes to distinct diagonal entries can have a rank-two mean. Stacking the factors represents that mean exactly [2], and a correction to the base weights can carry the residual [3]. We consider a recipient who must keep the base weights fixed and install a single adapter within a rank budget. Even a correctly computed mean can lose information when the server converts it to the allowed rank [4].

What evidence should accompany that adapter? VeriLoRA [5] verifies the steps of fine-tuning. The closest protocol to our setting, FLAGuard [6], lets clients check the aggregation of each masked factor and the multiplication of the two aggregates. Suppose those checks establish the prescribed result exactly. The opening example still applies. Conversely, a server could return either client's factors in that example and reproduce the desired matrix exactly without returning the average factors. **Given only authenticated digests of the client factors, how can a recipient check that the downloaded adapter approximates the mean of the client products within agreed error bounds?**

Closeness has two practical meanings. A small matrix residual limits the change on any unit input, but concentrating that residual in a frequently excited direction can make the mean squared change large under the layer's input distribution. A calibration metric accounts for that direction [7], yet it can assign little weight to directions that later become important. We bound both the Frobenius norm of the residual and the root-mean-square output change under an approved, trace-normalized input second moment. Together the bounds also control every mixture of the calibrated and isotropic second moments (§3.2).

These requirements can change which adapter a server should release. In one federated round on TinyStories-1M [8], selecting for matrix error alone gave an activation error of 0.002287. Selecting for activation error alone gave a matrix error of 0.002130. A third choice from the same rank-eight pool met both limits of 0.002 (Figure 1a). Across 48 rounds, activation-only selection gave the lowest mean prediction divergence on held-out text, yet exceeded the matrix limit in five rounds. We therefore measure prediction quality separately from compliance with the release policy.

We introduce **zkFedLoRA**, a zero-knowledge proof of both bounds for the quantized factors that the recipient downloads. The aggregation server sees the client factors. It can change its search procedure, including the rank it tries within a circuit's capacity, without changing the acceptance rule. The recipient authenticates the round record, metric commitment and verification key, checks the downloaded factors against the release digest and verifies a proof for each projection. This design leaves training, calibration and the choice of a search algorithm outside the proof.

The cost of proving both bounds depends on how the circuit represents the residual. Write it as $UV$ by concatenating the signed factors. A calibration sketch $X$ gives a second product $(XU)V$. Both squared norms use the same right Gram matrix $VV^\top$, so the prover can avoid forming a dense residual. The side length of that Gram matrix grows with the sum of the padded factor widths. We derive the arithmetic crossover and compare both implementations on matched inputs to see where the cost of building the Gram matrix outweighs its reuse (Figure 1b).

![A joint candidate satisfies both limits. Shared Gram is faster at two and four clients, close at ten, and slower at eleven and sixteen.](writing/figures/motivation.svg)

**Figure 1. Candidate choice and proof cost.** (a) Each point represents one rule applied to both projections. Each axis reports the maximum over the projections. The shaded region satisfies both limits. (b) On separate synthetic inputs, circles show paired proving-time ratios and diamonds show ratios of medians over four trials after warm-up. Values below one favor shared Gram. The gray band spans 0.95–1.05.

### Contributions

1. **A release guarantee for federated LoRA (§§3–4).** We bind a proposed adapter to an authorized round. Two integer comparisons bound its error against the mean of the updates encoded by the committed Q16 client factors. The verifier checks both bounds without receiving the client factors or replaying the search.
2. **Rank feasibility and candidate selection (§4.1, §§6.1–6.2).** We characterize the smallest attainable worst error at a given rank in real arithmetic and separate it from what a finite quantized search can establish. In four of 48 rounds neither single-objective choice passed. Joint selection recovered three at rank eight. In the remaining round our search raised one projection to rank nine. Across all 48 rounds, the 96 projection proofs verified on replay, with a mean first verification time of 3.35 ms.
3. **Two circuits and their cost boundary (§4.3, §§6.3–6.4).** We implement the same Groth16 [9] statement with Dense and shared Gram arithmetic. Reusing a Gram matrix sped up proving by 1.54× to 4.27× across three byte-model widths with two clients and rank two. At width 64 and rank eight, Dense won all eight paired synthetic trials with 11 or 16 clients.

## 2. Background and related work

**Constructing a global adapter.** We use row inputs, absorb fixed scaling into the factors and write the update as $B_i A_i$. FLoRA [2] identifies the cross-client terms in separate factor averages and stacks factors to avoid them. FedEx-LoRA [3] puts the correction into the base model. FlexLoRA [4] redistributes a full aggregate via SVD. FedPA-LoRA [10] reconstructs a rank-constrained adapter in product space without materializing the dense mean. These are choices about how to construct or represent an update. A recipient with only input digests cannot evaluate the residual of a particular download by inspecting its factors alone.

**Verifying training, inference and aggregation.** Secure aggregation can address provenance and accountability for a sum [11]. SecLoRA [12] uses functional encryption to aggregate low-rank products exactly. VeriLoRA [5] covers forward and backward computation and updates during fine-tuning. ZKLoRA [13] checks a private adapter's computation with a base model through multi-party inference. These guarantees concern different points in the life of an adapter.

**The closest comparison.** FLAGuard [6, Fig. 2, Algorithms 3–4] targets a malicious server and semi-honest clients. A trusted authority supplies masking material. Clients exchange homomorphic hashes of sampled, convolved submatrices (IGSCC). The server receives the full expanded and permuted factors, aggregates the two sides separately and multiplies the results. Clients check hashes for the aggregate factors and embedded diagonal values for the multiplication. The sampling reduces the data used in verification. The update path still uses the full masked factors.

FLAGuard's Algorithm 3 and Theorem 1 write a product of sums, Figure 2 depicts averages and §V reports sample-count weighting. We retain the common operation order and use equal weights solely to isolate its numerical effect under our reference. Section 3.1 gives the resulting discrepancy. The discrepancy can occur when all parties follow the prescribed rule. Our setting trades away confidentiality from the server, which needs the factors as its private witness. A recipient can check the release using authenticated public information without participating in a peer hash exchange.

**Table 1. Evidence available to the recipient and the role of low rank.**

| Work | Computation or guarantee | Implication for a rank-limited release |
|---|---|---|
| FLoRA [2], FedEx-LoRA [3] | Exact representation through stacking or a base-weight correction | The recipient needs capacity for the stack or permission to update the base. |
| FlexLoRA [4], FedPA-LoRA [10] | Reconstruction at a target rank | The resulting factors are candidates whose error can be evaluated against a product mean. |
| SVD-LLM [7] | Input-aware weight compression | Calibration motivates an output-sensitive error measure. |
| Yang et al. [11], SecLoRA [12] | Verifiable aggregation of updates and secure exact aggregation of products, respectively | A subsequent lossy release requires its own error criterion. |
| VeriLoRA [5], ZKLoRA [13] | Fine-tuning computation and private adapter inference, respectively | The reference computation concerns training or inference. |
| FLAGuard [6] | Participating clients check the aggregated factors and their product. Masking aims to hide individual factors from the server. | The prescribed product can differ from the mean of individual products even when computed exactly. |
| zkFedLoRA | The server sees individual factors. A recipient checks two bounds on a digest-bound adapter. | Any candidate satisfying the same authorized inequalities is admissible. |

**Calibration and evaluation.** SVD-LLM [7] uses whitening to connect truncation to output error. Our real-valued rank analysis specializes two-criterion dimensionality reduction [14] to two views of one reference. The proof checks the final quantized candidate. To isolate its cost, we compare circuits for the same inputs, predicates, curve and proof system. Timings for training verification, masked aggregation and release verification cover different operations and trust assumptions.

## 3. What the recipient accepts

### 3.1 Reference and two error bounds

For one projection let client $i$ supply factors $B_i\in\mathbb R^{d\times r_i}$ and $A_i\in\mathbb R^{r_i\times m}$. The symbols denote decoded fixed-point values. For $n$ equally weighted clients and proposed factors $B,A$, define

$$
T=\frac{1}{n}\sum_{i=1}^{n} B_i A_i,\qquad E=BA-T.
$$

The reference uses the products of the clients' quantized factors before any rank truncation by the server. It need not fit the release budget.

**Factor averaging and rounding.** For a common inner dimension, let $\bar B,\bar A$ be the arithmetic means. Expanding around them gives the identity

$$
T-\bar B\bar A
=\frac{1}{n}\sum_i (B_i-\bar B)(A_i-\bar A)
=\frac{1}{n^2}\sum_{i<j}(B_i-B_j)(A_i-A_j).
$$

Indeed, expanding the pairwise sum gives $n\sum_i B_i A_i-(\sum_i B_i)(\sum_i A_i)$. The discrepancy vanishes if either factor is shared, and it can also vanish by cancellation. For two opposite signed factorizations in §1 it equals the entire reference. Changing coordinates independently via $B_i S_i,S_i^{-1}A_i$ preserves $T$ for invertible $S_i$ in exact arithmetic. Separate means generally change. In the circuit, product invariance applies only if the decoded products remain equal. Factor digests bind the actual encodings.

Rounding the two means to Q16 adds a separate effect. Write $\delta_B,\delta_A$ for the rounding increments. The baseline's residual is

$$
E_{\mathrm{factor}}=-(T-\bar B\bar A)+\delta_B\bar A+\bar B\delta_A+\delta_B\delta_A.
$$

The [matched numerical baseline](../experiments/utility/factor_mean/) scores the rounded product directly and records the pre-rounding discrepancy separately. It uses the equal-weight convention above. We make no inference about FLAGuard's end-to-end cost or accuracy from this control.

**Acceptance.** Given a sketch $X\in\mathbb R^{s\times d}$ with $s=8$ and an isotropic tail $t\geq 0$, define

$$
G=\frac{d(tI+X^\top X)}{dt+\lVert X\rVert_F^2},
\qquad dt+\lVert X\rVert_F^2>0.
$$

A projection passes if and only if

$$
e_p=\lVert E\rVert_F\leq \epsilon,\qquad
e_a=\sqrt{\operatorname{tr}(E^\top G E)}\leq\epsilon,\qquad
\epsilon=1/500.
$$

Both are absolute errors. For a random row input $x$ with second moment $\mathbb E[x^\top x]=G$, the mean squared output change at that projection is $\mathbb E[\lVert xE\rVert_2^2]=e_a^2$. This identity holds for the specified second moment and the same input on both sides. A downstream layer may receive different inputs once several projections change.

In the training study we run the uncompressed reference on calibration windows, normalize the empirical input second moment to trace $d$, and retain its top eight eigendirections. We set $t$ to the mean of the remaining eigenvalues. A retained eigenpair $(\lambda_j,q_j)$ contributes a row $\sqrt{\max(\lambda_j-t,0)}q_j^\top$ to $X$. We round $X$ and $t$ and normalize again through the displayed formula. The proof binds this final metric. Calibration quality remains an external assumption.

### 3.2 When do the tests differ?

The metric is positive semidefinite with trace $d$. For $G=I$ the two tests coincide. Otherwise some eigenvalue exceeds one and another is below one. For a residual $E=a q v^\top$ with unit eigenvector $q$ and unit $v$, the two errors are $|a|$ and $|a|\sqrt{\lambda_q}$. Along the first direction, choosing $|a|=\epsilon$ passes the parameter test and fails the activation test. Along the second, choosing $|a|$ just above $\epsilon$ reverses the outcome. This establishes non-implication in the real residual space. Figure 1a gives an instance among quantized candidates.

**Proposition 1 (input second moments).** Write $\ell_H(E)=\operatorname{tr}(E^\top H E)$ and $M_w=(1-w)I+wG$. A release passes exactly when $\ell_{M_w}(E)\leq\epsilon^2$ for every $w\in[0,1]$. If a deployment second moment $H$ satisfies $\lVert H-M_w\rVert_2\leq\eta$ for some such $w$ (spectral norm), the same release obeys $\ell_H(E)\leq(1+\eta)\epsilon^2$.

*Proof.* The squared error on the segment is $(1-w)e_p^2+w e_a^2$. Its maximum is at an endpoint. For the perturbation, sum $u^\top(H-M_w)u\leq\eta\lVert u\rVert_2^2$ over columns $u$ of $E$. The extra term is at most $\eta e_p^2$. $\square$

This is a conditional bound on one layer at a common input scale. The proof supplies no estimate of $\eta$ for future data.

### 3.3 Statement, witness, and trust

An untrusted aggregation server sees the client factors and may choose any release. A recipient trusts the circuit specification and its verification key. It also obtains an authenticated round record and an approved metric commitment independently of the server's proof. The record identifies the round state, ordered client identifiers, unit weights, client factor digests, candidate digest, and residual threshold. A recipient recomputes the candidate digest from the delivered factors using the agreed capacity encoding. Without that check, the proof concerns a digest with no established connection to the downloaded adapter.

The two public field elements are the authorization digest and the metric commitment. The witness contains the client and candidate factors, the authorization fields, the sketch, its tail, and a nonzero salt. The circuit recomputes the factor digests, the authorization digest, and the salted metric commitment using domain-separated Poseidon2 hashing [15]. It checks the unit weights, the fixed threshold, the encoding ranges, the positive normalizer, and both inequalities. The verification key determines the circuit dimensions and implementation.

Our single-machine experiments simulate authorization and run circuit-specific setup locally. A deployment needs a trusted key distribution and setup process, a policy for participation, and a way to approve the metric. The proof leaves client training, the origin of calibration examples, and the server's access to individual updates outside its scope. Public digests and metadata can reveal repeated values and participation. The protocol provides no secure aggregation service for hiding factors from the server.

## 4. Constructing and proving a release

### 4.1 Search outside the circuit

We search independently for the two projections. A failed search at a given rank can reflect the rank budget, the choice of candidates or their encoding. To distinguish these possibilities, we first ask what could be attained over all real matrices. Write $a(Y)=\ell_I(Y-T)$ and $b(Y)=\ell_G(Y-T)$. For $0\leq w\leq1$, take $L_w^\top L_w=M_w$ and let $\sigma_j$ denote descending singular values.

**Proposition 2 (continuous rank feasibility).** For integer $1\leq r\leq\min(d,m)$, the smallest attainable maximum squared error is

$$
\min_{\operatorname{rank}(Y)\leq r}\max\{a(Y),b(Y)\}
=\max_{0\leq w\leq1}\phi_r(w),\qquad
\phi_r(w)=\sum_{j>r}\sigma_j(L_w T)^2.
$$

*Proof.* Let $\Pi$ project orthogonally onto an $r$-dimensional subspace containing the rows of $Y$. In $Y-T=(Y-T\Pi)-T(I-\Pi)$ the two terms have orthogonal row spaces, even after any common left multiplication. Replacing $Y$ by $T\Pi$ can only decrease both errors. For each $w$, minimizing the weighted sum $(1-w)a+w b$ over these projectors retains the top $r$ right singular directions of $L_wT$ and gives $\phi_r(w)$. This proves the lower bound.

For equality, take a maximizer $w_*$ of the continuous concave lower envelope $\phi_r$. Each projector contributes an affine function of slope $\Delta=b(T\Pi)-a(T\Pi)$. Among minimizing projectors at $w_*$ the smallest slope gives the right derivative and the largest gives the left derivative, wherever defined. To see the first statement, an active line bounds the right difference quotient from above. A minimizer at $w_*+h$ bounds it from below by its slope. Compactness gives an active limit point as $h$ tends to zero. Reversing the direction gives the other statement.

At an interior maximum the active slopes therefore bracket zero. All minimizing projectors include the eigenspaces of $T^\top M_{w_*}T$ above the cutoff and choose the remaining directions within the tied eigenspace. One choice of a fixed-dimensional subspace there can be rotated continuously into any other. Continuity of the slope gives a minimizer with $a=b$. At $w_*=0$ choose a nonpositive slope, so $a\geq b$. At $w_*=1$ choose a nonnegative slope, so $b\geq a$. In each case the larger error equals $\phi_r(w_*)$. $\square$

This two-criterion projection argument is related to [14]. Any exact value $\phi_r(w)>\epsilon^2$ rules out rank $r$ even before quantization. Conversely, a feasible real solution need not survive Q16 rounding. At a singular-value tie, an arbitrary choice of singular vectors can also miss a balanced solution. Our implementation certifies only the candidate it finds. We have no rank-eight infeasibility certificate for the round that used rank nine.

For example, take $T=\operatorname{diag}(3,2)$, $G=\operatorname{diag}(1/2,3/2)$ and $r=1$. The tail energy is $\min\{9-9w/2,4+2w\}$, maximized at the tie $w=10/13$. Retaining a coordinate axis gives a worst squared error of either 6 or 9. Discarding the direction $u=(2,3)^\top/\sqrt{13}$ instead gives $Y=T(I-uu^\top)$ with $a(Y)=b(Y)=72/13$. A search that always picks a coordinate axis in a tie misses this optimum.

**Search used in the experiments.** For each weight we choose the leading $r$ right singular vectors $V_r$ of $L_wT$ and set $Y_w=T V_r V_r^\top$. The implementation uses Cholesky for positive definite metrics. The proposition also covers singular metrics via a square root. Slopes of active lines of the concave envelope are nonincreasing with $w$, which motivates bisection on $\Delta(Y_w)=b(Y_w)-a(Y_w)$.

We evaluate the two endpoints and 15 midpoints by bisection. When $\Delta(Y_w)>0$, the search increases the lower weight bound. Otherwise it decreases the upper bound. We split each $Y_w$ into two factors using the square roots of its singular values, round to Q16, discard duplicate encodings, and recompute the errors. The search can return fewer than 17 distinct candidates.

The parameter and activation rules minimize $e_p$ and $e_a$ on this common set. The joint rule minimizes $\max(e_p,e_a)$. With equal tolerances, the minimum of that score is at most $\epsilon$ exactly when some candidate in the set passes. Thus the informative empirical question is how often the set contains a passing compromise even though both single-objective choices fail. We use integer comparisons for the final decision.

Each round starts its search at rank eight. Only a failing projection retries at higher ranks, up to twelve in the numerical study. If no candidate passes, the round stops. The proof replay supports capacity nine, sufficient for the observed candidates. A larger candidate would require a different authorized circuit. Search failure leaves open whether another candidate of the same rank could have passed.

### 4.2 Integer acceptance

Write hats for stored integers. The two factors have 16 fractional bits each, the sketch has 24, and the tail has 48. Choose the residual sign used by the implementation and set

$$
R=\sum_i\widehat B_i\widehat A_i-n\widehat B\widehat A,\quad
D=(n\,2^{32})^2,\quad P=\lVert R\rVert_F^2,\quad Q=\lVert\widehat X R\rVert_F^2.
$$

**Lemma 1 (integer comparison).** Let $L=d\widehat t+\lVert\widehat X\rVert_F^2>0$. The two bounds on decoded factors hold exactly when

$$
500^2 P\leq D,\qquad 500^2 d(\widehat tP+Q)\leq DL.
$$

*Proof.* Each factor product has 32 fractional bits, so $E=-R/(n\,2^{32})$. The factor $2^{-48}$ is common to the numerator and denominator of the normalized metric. Substitution gives $e_p^2=P/D$ and $e_a^2=d(\widehat tP+Q)/(DL)$. Both denominators are positive. Squaring the bounds and clearing the denominators yields the comparisons. $\square$

No floating-point error estimate enters the circuit. The integers capture the effects of rounding on the proposed adapter and use the rounded client products as the reference. Appendix A gives bounds for the field comparisons.

### 4.3 Two circuits for the same quantities

Let $k$ be the sum of all represented client ranks and the candidate rank. With a common padded capacity $c$, $k=(n+1)c$. Form

$$
U=[\widehat B_1,\ldots,\widehat B_n,-n\widehat B],\qquad
V=[\widehat A_1^\top,\ldots,\widehat A_n^\top,\widehat A^\top]^\top.
$$

The **Dense** circuit forms $R=UV$ of shape $d\times m$, then $\widehat X R$ of shape $s\times m$, and sums their squared entries. The **shared Gram** circuit first computes $Z=\widehat X U$ and reuses the right Gram matrix $H=VV^\top$.

**Lemma 2 (shared computation).** The shared circuit can compute both quantities without materializing $R$.

$$
P=\langle U^\top U,H\rangle_F,\qquad
Q=\langle Z^\top Z,H\rangle_F.
$$

*Proof.* For any conformable $W$,

$$
\lVert WV\rVert_F^2
=\operatorname{tr}(V^\top W^\top WV)
=\operatorname{tr}(W^\top W VV^\top)
=\langle W^\top W,H\rangle_F.
$$

Take $W=U$ and $W=Z$. Symmetry lets us evaluate each upper-triangular entry of $H$ once, doubling its contribution off the diagonal. $\square$

Counting scalar multiplications in these two norm computations gives

$$
C_{\mathrm{Dense}}=dmk+sdm+dm+sm,\qquad
C_{\mathrm{Gram}}=sdk+(d+m+s+2)\frac{k(k+1)}{2}.
$$

The first term of $C_{\mathrm{Gram}}$ forms $Z$. Each triangular position then needs dot products of lengths $d,m,s$ and two products with the shared entry. These counts exclude constant multipliers, factor preparation, commitments and comparisons.

**Arithmetic crossover.** Put $\alpha=(d+m+s+2)/2$, $\beta=\alpha+sd-dm$ and $\gamma=(s+1)dm+sm$. The difference $C_{\mathrm{Gram}}-C_{\mathrm{Dense}}=\alpha k^2+\beta k-\gamma$ has exactly one positive root because $\alpha,\gamma>0$. Shared Gram uses fewer multiplications exactly when

$$
0<k<k_*=\frac{-\beta+\sqrt{\beta^2+4\alpha\gamma}}{2\alpha}.
$$

For square width $d$ and fixed sketch height, $k_*/d\to1$ as $d$ grows, by dividing the quadratic at $k=xd$ by $d^3$. With $s=8$ and $d=m=64$, $k_*\approx59.97$. At capacity eight the arithmetic count thus favors Gram through six clients and Dense from seven. The observed medians are still close at ten clients (§6.4). The formula predicts a change in scalar work. R1CS overhead, FFT domain sizes and execution costs determine where elapsed times cross.

### 4.4 From a proof to a round update

For each seed the host maintains a sequence of projection records. A state digest links the round and projection metadata, the preceding record, the verification-key fingerprint, and the metric commitment. The host processes the output projection followed by the value projection. The prover produces a BN254 Groth16 proof [9] for each. After serialization, a separate verifier process checks both proofs and their expected public statements. The host installs the pair only after both succeed. The sequence is linked by the host, with no recursive proof of execution.

**Conditional acceptance claim.** Fix the approved record, metric commitment, factor encoding, circuit shape, and trusted verification key. Assume a correct setup, knowledge soundness of the proof system, binding of the digest encodings, and correct operation of the arithmetic and range gadgets. If the recipient matches the release digest and accepts the proof, then, except with negligible probability under these assumptions, the released product satisfies both bounds for the authorized inputs.

*Argument.* Knowledge soundness gives a witness satisfying the circuit for the two public inputs. Digest binding and the recipient's checks tie the ordered factors, candidate, and metric to the approved values. Range constraints give their signed integer interpretation and enforce a positive denominator. Lemma 2 identifies the same $P,Q$ for either circuit. The comparisons of Appendix A and Lemma 1 imply both decoded bounds. Conversely, correctly encoded openings satisfying the bounds yield a satisfying witness for either circuit, so completeness applies with its matching key.

Zero knowledge concerns the witness relative to the public statement. It cannot hide the released adapter, client metadata supplied separately, or facts implied by acceptance. The host enforces the actual rank and padding policy. The proof concerns the capacity-sized factors and certifies neither minimal rank nor correct execution of the search.

## 5. Evaluation protocol

We use single-machine federated simulations and distinguish four units of observation. Table 2 links each question to its records. The first two studies share all training rounds.

**Table 2. Experimental design.** Both tolerances are fixed at 1/500 throughout.

| Study | Inputs | Unit of comparison | Recorded evidence |
|---|---|---|---|
| [Matched choices](../experiments/results/utility/ablation/README.md) | TinyStories-1M, width 64, 4/11/4/11 clients | 12 seeds × 4 rounds, four rules per round | Rounded errors and held-out effects |
| [Proof replay](../experiments/results/utility/verified/README.md) | Same rounds, capacity 9 | 48 rounds × 2 projections | Public proofs, keys, states, and timings |
| [Width study](../experiments/results/utility/transfer/README.md) | Four models, two clients, rank 2 | 4 models × 3 seeds × 2 rounds × 2 projections | 48 matched pairs of public proofs |
| [Shape grid](../experiments/results/utility/boundary/README.md) | Three widths, three ranks, four client counts | 36 configurations plus supplemental probes | Circuit scans and timing records, with historical sources marked |

**Matched choices.** We freeze TinyStories-1M and adapt the output and value projections of its final attention layer. The study uses TinyStories text [8] and 12 consecutive initialization seeds, 33201–33212, with no feasibility screening or replacement. Training stories are disjoint across seeds. All seeds share 64 calibration windows and 64 separate test windows. Each window supplies eight next-token targets. Participating clients run two local steps. Only the accepted adaptive pair advances training. We also evaluate failed candidates offline against the exact product mean on the same round's updates.

For each candidate pair we measure the mean next-token KL divergence from the reference distribution to the candidate and the absolute difference in mean negative log-likelihood (NLL). We average over four rounds within each seed and apply two-sided paired sign tests to the 12 seed means. Holm correction covers two metrics and two fixed-rank comparisons. The tests concern prediction effects, conditional on the shared evaluation windows.

**Timing.** The proof workers use gnark on BN254 with Go 1.26.8 and four logical Go processors for the training replay and width experiments. We time proof generation and the first correct verification separately. Compilation, setup, training, serialization, communication, repeated verification, and negative controls are outside those timers. A second process uses the same library. Historical runs span execution environments, so we restrict circuit comparisons to matched inputs within comparable batches. We report generation speedup for the model study and explicitly label the inverse time ratio in the shape grid.

## 6. Results

### 6.1 How often does a different candidate suffice?

At rank eight the joint rule passed 47 rounds, compared with 42 for the parameter rule and 43 for the activation rule. A passing round requires both projections to satisfy both inequalities. A single-objective rule may minimize its own error and still exceed its own limit.

**Table 3. Matched decisions and immediate prediction effects.** The four outcome columns partition 48 rounds. “P only” means both projections met the parameter limit and at least one exceeded the activation limit. The definition for “A only” is symmetric. Lower prediction differences indicate closer agreement with the uncompressed reference.

| Selection | Both | P only | A only | Neither | Mean KL | Mean absolute NLL gap |
|---|---:|---:|---:|---:|---:|---:|
| Parameter, rank 8 | 42 | 5 | 0 | 1 | 1.572 × 10⁻⁵ | 0.0004081 |
| Activation, rank 8 | 43 | 0 | 5 | 0 | **2.875 × 10⁻⁶** | **0.0001099** |
| Joint, rank 8 | 47 | 0 | 0 | 1 | 5.720 × 10⁻⁶ | 0.0002472 |
| Joint, adaptive | **48** | 0 | 0 | 0 | 5.603 × 10⁻⁶ | 0.0002496 |

A post hoc match by seed and round shows what the aggregate counts conceal. At least one single-objective rule passed in 44 rounds. In the other four, both rules failed on the same projection. The joint rule found a passing rank-eight candidate in three of those four cases. These were the output projection in seed 33201, round 1, and the value projection in seed 33203, round 1, and seed 33209, round 2.

The remaining case was the value projection in the first round of seed 33209. Raising its rank from eight to nine reduced $(e_p,e_a)$ from $(0.00204628,0.00204500)$ to $(0.00102674,0.00080034)$. The next round returned to rank eight. Across all 96 projection decisions the initial searches took about 10.00 seconds in total. The additional rank-nine search took 0.089 seconds. This single recovery establishes feasibility for that update. It gives little information about the prevalence of recoverable failures.

**Predictive agreement.** Relative to parameter selection, fixed-rank joint selection reduced KL for 12 of 12 seeds and the absolute NLL gap for 10 of 12 (adjusted $p=0.00195$ and $0.03857$). Activation selection beat fixed-rank joint selection on both metrics for every seed (both adjusted $p=0.00195$). The extra parameter bound therefore changes the release decision even when the predictive comparison favors the activation rule. We cannot infer the final quality of four independently trained policies from these one-step comparisons.

### 6.2 Can the accepted updates be verified across rounds?

The replay regenerated the client updates and candidates along all 12 trajectories. Each trajectory contains eight projection proofs. All 96 proofs verified, including the transition to rank nine and back. The other 94 transitions stayed at rank eight. Both circuits used capacity nine throughout.

**Table 4. Replay cost per projection.** Times are arithmetic means. Client count and circuit change together, so these rows describe the deployed schedule.

| Clients | Circuit | Proofs | R1CS constraints | FFT domain | Prove (s) | Verify (ms) |
|---:|---|---:|---:|---:|---:|---:|
| 4 | Shared Gram | 48 | 373,689 | 524,288 | 5.001 | 3.423 |
| 11 | Dense | 48 | 954,769 | 1,048,576 | 11.436 | 3.277 |

Compilation and setup of the two resident circuits cost 6.785 and 224.317 seconds, respectively. Generation took 789.008 seconds in total. The first successful verifications took 0.322 seconds combined, averaging 3.350 ms per proof. Each serialized proof occupied 196 bytes and its serialized public input occupied 76 bytes. These sizes exclude verification keys, authorization records, and transport encoding.

The archived checks rejected four substitutions for every proof. The substitutions changed the round state, metric commitment, or verification key, or exchanged the candidate digest with the other projection from the same round. Each control yielded 96 rejections. These tests check consistency of this implementation with the intended statement. The conditional argument in Section 4.4 supplies the separate basis for interpreting acceptance.

### 6.3 What changes as the layer widens?

We fixed two clients and rank two, then proved each projection with both circuits using the same factors, candidate, and metric commitment. We varied the execution order across seeds, projections, and rounds. Each model contributed 12 pairs. All 96 proofs verified, and the shared implementation generated the proof faster in each of the 48 pairs.

**Table 5. Matched generation cost at rank two.** Each time is the arithmetic mean of three seed totals, each covering four proofs. Speedup is the geometric mean of the three within-seed Dense-to-Gram ratios. It can differ from the ratio of the displayed means.

| Base model | Width | Base parameters | Dense (s/seed) | Shared Gram (s/seed) | Speedup |
|---|---:|---:|---:|---:|---:|
| GPT-Neo TinyStories-1M | 64 | 3,745,984 | 11.68 | 6.04 | 1.96× |
| Byte Transformer | 64 | 830,592 | 12.93 | 8.48 | 1.54× |
| Byte Transformer | 128 | 3,234,048 | 29.69 | 12.76 | 2.33× |
| Byte Transformer | 256 | 12,759,552 | 95.59 | 22.21 | 4.27× |

The width comparison uses only the three 16-layer byte models. We trained one base per width for 256 steps on a fresh partition of TinyStories text. The three seeds vary the adapter initialization. Each seed ran two federated rounds with two local steps per client. A numerical pilot included the first seed at width 64 for each model family. All formal seeds were retained. These experiments measure proof cost under real gradient updates at small scale.

At width 256 the R1CS constraint count fell from 1,151,111 to 189,047, and the FFT domain shrank from $2^{21}$ to $2^{18}$. The three seed speedups were 5.16×, 3.39×, and 4.46×. Mean verification time was 4.90 ms for Dense and 5.43 ms for shared Gram. Generation dominated the measured online proof cost, but a verifier alone saw no corresponding speedup. The maximum observed errors in this study were below 0.000018 and 0.000063, respectively. These workloads say little about the need to increase rank near the limits.

### 6.4 Where does the shared circuit lose its advantage?

The grid covers widths 64, 128, and 256, ranks 2, 4, and 8, and client counts 2, 4, 8, and 16. Both circuits compiled and solved for all 36 configurations. We have two-sided timings for 35, comprising 27 new measurements and 8 reused configurations. The latter include three byte-model configurations from Section 6.3. One pair of timings spans hosts and is excluded. The other incomplete configuration has only a shared-Gram timing.

![Three width panels show the ratio of median Gram to Dense generation time for each rank and client count. Two cells have no comparable ratio.](writing/figures/boundary.svg)

**Figure 2. Relative proving time by shape.** Here $\rho=\operatorname{median}(t_{\mathrm{Gram}})/\operatorname{median}(t_{\mathrm{Dense}})$, so lower is better for shared Gram. The interval 0.95–1.05 is descriptive. The two unscored cells correspond to split hosts at 128 × 8 × 16 and a missing Dense result at 256 × 8 × 16. The latter process exceeded the available memory in earlier attempts. Neither outcome counts as a win.

Among 34 comparable configurations, 31 fell below 0.95, two lay within the 5% band, and one exceeded 1.05. The [synthetic generator](../proof/activation_scale_test.go) draws small signed Q16 integers between −32 and 32 so that both paths see feasible inputs. Small configurations alternate execution order. Larger ones run the circuits in separate processes, which can introduce order effects. Historical records retain their original repetitions. Counting cells describes the grid and gives no workload-weighted probability of a speedup.

**Table 6. Local comparison at width 64 and rank eight.** We isolate the alternating runs in Figure 1b, discarding one warm-up per circuit. Ten and eleven clients are additional probes outside the main grid. Times are medians in seconds. The two domain columns give base-two exponents.

| Clients | Dense (s) | Gram (s) | Gram / Dense | Gram faster | Dense domain | Gram domain |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 3.155 | 2.496 | 0.791 | 4/4 | 18 | 18 |
| 4 | 5.175 | 4.632 | 0.895 | 4/4 | 19 | 19 |
| 10 | 8.865 | 8.855 | 0.999 | 1/4 | 20 | 20 |
| 11 | 10.235 | 13.077 | 1.278 | 0/4 | 20 | 21 |
| 16 | 13.322 | 15.024 | 1.128 | 0/4 | 21 | 21 |

At ten clients, $k=88$. The formulas in Section 4.3 give 397,824 multiplications for Dense and 585,464 for shared Gram. Despite this difference the median generation times were about 10 ms apart, and shared Gram won just one of four pairs. Increasing the client count to eleven raised the shared circuit from 977,743 to 1,118,081 constraints, crossing a power-of-two domain boundary. Dense stayed in the smaller domain. At sixteen clients both domains were equal and Dense still won every pair. The domain change helps locate a useful region to benchmark. It cannot explain the entire timing difference or establish a universal client-count threshold.

## 7. Discussion and limitations

**What should a recipient demand?** The choice of metric and tolerance is a policy decision. Trace normalization makes the two scales comparable when input energy is isotropic. A calibration sample can still misrepresent later traffic. The unweighted bound limits the total residual under such a mismatch, while the calibrated bound refers to the agreed metric. Neither directly bounds a sequence loss, and the numerical value 1/500 should be reassessed for other layer scales.

**What should the server prepare?** Under a common capacity, the proving cost follows the padded dimensions even when the selected rank falls. A resident menu of circuits pays compilation and setup once per deployed shape. Its total cost also depends on how many requests each circuit serves. The replay shows why separating startup from online time matters. The supplementary capacity studies in Appendix B show that adding a circuit can increase lifetime cost.

**What remains uncertain?** The calibration and training procedures run on a trusted experimental host. The measured trajectories cover two projections and four rounds, and the width comparison uses one base model per width. Longer training, independent pretraining runs, multiple domains, and larger client populations could change both candidate feasibility and the timing boundary. The incomplete grid leaves two large configurations unresolved. We draw no speed comparison for either one.

## 8. Conclusion

A recipient can verify the approximation made by a federated LoRA server while leaving the server free to search for a suitable adapter. In the observed training rounds, changing the candidate at fixed rank accounted for most of the additional acceptances, and our search raised the rank of one projection. Sharing a Gram matrix reduced generation cost most clearly for wide layers with small concatenated rank. As the number of contributing factors grew, the direct circuit became competitive and sometimes faster. Both paths enforce the same decision about the released update.

## Appendix A. Arithmetic ranges for the evaluated shapes

The [committed sketch](../proof/activation_commit.go), [factor encoding](../proof/statement_poseidon.go), [authorization](../proof/aggregation_error.go), and [comparison circuit](../proof/activation.go) specify the following integer interpretation. We restrict this argument to $d=m\in\{64,128,256\}$, $s=8$, $2\leq n\leq16$, unit weights, and a common capacity $c\leq16$. The largest measured capacity in Sections 5–6 was nine.

| Encoded input | Constrained range | Encoding for the digest |
|---|---|---|
| Factor entry | $[-2^{31},2^{31})$ | Bias by $2^{31}$, up to seven 32-bit digits per field element |
| Sketch entry | $[-2^{28},2^{28})$ | Bias by $2^{28}$, eight 29-bit digits per field element |
| Tail | $[0,2^{49})$ | One field element |
| Salt | Nonzero field element | Included with the shape-specific metric domain |

The largest packed strings have 224 and 232 bits. Shapes fix the digit counts. Both fit below the [BN254 scalar field modulus](https://pkg.go.dev/github.com/consensys/gnark-crypto/ecc/bn254/fr), which exceeds $2^{253}$. The same range-checked entries feed the digest and the norm calculations.

A factor product entry has magnitude at most $c\,2^{62}$. Consequently each residual entry has magnitude at most $2nc\,2^{62}\leq 2^{71}$. The following conservative bounds include all rows and columns.

$$
\begin{aligned}
P &\leq 2^{16}2^{142}=2^{158},\\
|(\widehat X R)_{ij}| &\leq 2^8 2^{28}2^{71}=2^{107},\\
Q &\leq 2^{11}2^{214}=2^{225},\\
F=\widehat tP+Q &<2^{226},\qquad 0<L<2^{68},\qquad D\leq2^{72}.
\end{aligned}
$$

The trace is a sum of nonnegative terms and the circuit excludes zero. The Gram identities are polynomial identities over the field as well as over the integers. The bounds on the final integer quantities therefore suffice to interpret the outputs of either arithmetic path.

**Parameter check.** Since $P$ is an integer, the threshold is $\lfloor D/500^2\rfloor$. The circuit decomposes the threshold minus $P$ into 178–190 bits for this range of shapes. A nonnegative difference fits. A negative difference has magnitude at most $2^{158}$, so its residue is too large to fit.

**Activation check.** Each evaluated width divides $D$ exactly. The usual branch decomposes $(D/d)L-500^2F$ into 248 bits. A nonnegative value is below $2^{140}$ and a negative value has magnitude below $2^{244}$. For $d=64$, $n=4$, and $c\leq8$, the retained branch decomposes $DL-64\cdot500^2F$ into 240 bits. Its positive part is below $2^{140}$ and its negative magnitude below $2^{250}$. In both branches a negative difference reduces to a residue larger than the permitted range. This argument concerns the specified encodings and assumes correct enforcement of the range and bit-decomposition constraints.

## Appendix B. Reproduction and ancillary evidence

**Evidence snapshot.** The [archived records](https://github.com/NIkok0/zkFedLoRA/tree/b98637e45e898f3e86e6c4a7eb44ab8785259f6b/experiments/results/utility) distinguish numerical decisions from cryptographic proofs. The [replay instructions](../experiments/utility/verified/README.md) and [width-study instructions](../experiments/utility/transfer/README.md) describe verification from serialized proofs without loading the language models. A verifier must pin the expected keys and reference records from a trusted source. With the training assets, the replay code can additionally reconstruct the ordered, padded factor digests locally. Public verification alone cannot establish training provenance. The repository omits the original model files and optimizer caches.

The [timing grid](../experiments/results/utility/boundary/measured.csv) contains results of verification during measurement. The standalone benchmarks retain timings and omit the proof bytes. The [interruption log](../experiments/results/utility/boundary/LOG.md) documents the two unresolved comparisons. The [figure scripts](writing/figures/) read only archived tables.

**Capacity costs.** A [separate historical analysis](../experiments/results/utility/paper/README.md) repeated the request mix of a 12-round block twenty times in a cost projection. On an SVD trajectory, capacities 9 and 10 saved an estimated 5.22% relative to capacity 10 alone. On a different dual-error trajectory, capacities 8 and 9 increased estimated cost by 7.51% relative to capacity 9. These are extrapolations from different workloads. They cannot rank the candidate algorithms.

**Load variation.** In a [synthetic routing study](../experiments/results/utility/tail/README.md), mean and maximum regret were 0.61% and 7.16% for the robust policy. Only 4,106 of 5,000 stratified paired resamples met both the 3% mean and 10% maximum targets. The resulting 82.12% fell short of the prespecified 95% criterion. This sensitivity to timing variation limits the case for a fixed routing rule.

## References

1. Edward J. Hu et al. [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685). arXiv:2106.09685, 2021.
2. Ziyao Wang et al. [FLoRA: Federated Fine-Tuning Large Language Models with Heterogeneous Low-Rank Adaptations](https://arxiv.org/abs/2409.05976). arXiv:2409.05976, 2024.
3. Raghav Singhal, Kaustubh Ponkshe, and Praneeth Vepakomma. [FedEx-LoRA: Exact Aggregation for Federated and Efficient Fine-Tuning of Foundation Models](https://arxiv.org/abs/2410.09432). arXiv:2410.09432, 2024.
4. Jiamu Bai et al. [Federated Fine-tuning of Large Language Models under Heterogeneous Tasks and Client Resources](https://proceedings.neurips.cc/paper_files/paper/2024/hash/1a134b50202088aa8c595cc99b310e5a-Abstract.html). NeurIPS, 2024.
5. Guofu Liao et al. [VeriLoRA: Fine-Tuning Large Language Models with Verifiable Security via Zero-Knowledge Proofs](https://www.ndss-symposium.org/ndss-paper/verilora-fine-tuning-large-language-models-with-verifiable-security-via-zero-knowledge-proofs/). NDSS, 2026.
6. Tianyou Zhang, Haiyang Yu, Yuwen Chen, Shuo Wang, and Zhen Yang. [FLAGuard: Efficient Verifiable Federated LoRA of Large Language Models](https://doi.org/10.1109/TMC.2025.3641570). IEEE Transactions on Mobile Computing 25(5), 7182–7195, 2026.
7. Xin Wang, Yu Zheng, Zhongwei Wan, and Mi Zhang. [SVD-LLM: Truncation-aware Singular Value Decomposition for Large Language Model Compression](https://arxiv.org/abs/2403.07378). arXiv:2403.07378, 2024.
8. Ronen Eldan and Yuanzhi Li. [TinyStories: How Small Can Language Models Be and Still Speak Coherent English?](https://arxiv.org/abs/2305.07759). arXiv:2305.07759, 2023.
9. Jens Groth. [On the Size of Pairing-Based Non-interactive Arguments](https://doi.org/10.1007/978-3-662-49896-5_11). EUROCRYPT, 2016.
10. Juseok Jeon et al. [FedPA-LoRA: Product-Aligned Framework for Mitigating Aggregation and Initialization Errors in Heterogeneous Federated LoRA](https://arxiv.org/abs/2608.15381). arXiv:2608.15381, 2026.
11. Xiaoyi Yang et al. [Accountable and Verifiable Secure Aggregation for Federated Learning in IoT Networks](https://ieeexplore.ieee.org/document/9964025/). IEEE Network 36(5), 173–179, 2022.
12. Jiangtao Li, Wei Zhang, Chen Gong, Jason (Minhui) Xue, and Junqing Gong. [SecLoRA: Secure Aggregation of Low-Rank Matrix Products via Functional Encryption](https://eprint.iacr.org/2026/1212). Cryptology ePrint Archive, 2026/1212, 2026.
13. Bidhan Roy, Peter Potash, and Marcos Villagra. [ZKLoRA: Efficient Zero-Knowledge Proofs for LoRA Verification](https://arxiv.org/abs/2501.13965). arXiv:2501.13965, 2025.
14. Uthaipon Tantipongpipat et al. [Multi-Criteria Dimensionality Reduction with Applications to Fairness](https://papers.neurips.cc/paper_files/paper/2019/hash/2201611d7a08ffda97e3e8c6b667a1bc-Abstract.html). NeurIPS, 2019.
15. Lorenzo Grassi, Dmitry Khovratovich, and Markus Schofnegger. [Poseidon2: A Faster Version of the Poseidon Hash Function](https://eprint.iacr.org/2023/323). Cryptology ePrint Archive, 2023/323, 2023.
