# zkFedLoRA: Low-Rank Proofs for Error-Bounded Federated Adapter Aggregation

Working draft · Introduction, problem formulation and method

## 1. Introduction

A federated server can receive a collection of low-rank updates and still face a high-rank aggregation problem. Even if each client returns a rank-eight update, the average product can have rank greater than eight. Distributing a compact adapter therefore requires a choice of approximation. Verifying that the server followed a particular factor-averaging algorithm would leave a separate question unanswered. How much did the resulting update change the aggregate?

We study an acceptance rule for the released adapter. The first bound measures the discrepancy between its matrix product and the mean client product. The second weights that discrepancy by a calibrated activation metric. An error concentrated in directions frequently used by a layer can have a larger effect than its unweighted norm suggests. Conversely, a metric fitted on a limited calibration sample can underweight errors in other directions. Checking both quantities makes the two tolerances explicit. Whether this rule improves language-model predictions is an empirical question.

The same acceptance rule admits different arithmetic implementations. A direct product computes every residual entry. A factored implementation can instead reuse a Gram matrix across the two tests. As the number of clients grows, the inner dimension of the factored residual grows with it. We therefore compare both implementations and account separately for the one-time cost of preparing circuits of different capacities.

Our evaluation separates three questions. Can a rounded candidate satisfy both bounds at a given rank? How does it alter predictive distributions on held-out text? How much time does it take to prove and verify the relation? We use common client updates for the first two questions and matched proofs for the third. We report capacity-cost projections separately from measured training runs.

## 2. Problem formulation

Consider a single layer with row-vector inputs and equal participation weights. Let client i submit factors $B_i$ and $A_i$ with product $B_i A_i$ of shape $d \times m$. Let $T = n^{-1} \sum_i B_i A_i$ and let $E = B A - T$ for a proposed server adapter. For a nonnegative tail $t$ and a sketch $X$ with eight rows, define

$$
G = d (t I + X^\top X) / (d t + \lVert X\rVert_F^2).
$$

The denominator must be positive. The conjunction requires

$$
e_p^2 = \lVert E\rVert_F^2 \leq \epsilon_p^2, \qquad
e_a^2 = \operatorname{tr}(E^\top G E) \leq \epsilon_a^2 .
$$

We use $d=m=64$ and $\epsilon_p=\epsilon_a=0.002$ in the TinyStories study. The normalized metric is an approximation to the input second moment. Its bound concerns a layer output under that metric. It provides no direct guarantee on sequence loss or distribution shift.

The verifier must obtain an authorized round statement and metric commitment independently. The relation checks consistency of the supplied factor and sketch openings with the commitments and checks the two residual bounds. It does not certify local optimization, client data quality, calibration provenance, optimality of the chosen rank, or secure aggregation. A deployment must specify how the approved metric is established and which parties see client factors. In the numerical ablation the simulator has access to those factors and computes the metric from the exact aggregate.

## 3. Method

### 3.1 Integer acceptance

Write a hat for an integer encoding. Factors use Q16, sketch entries Q24 and the tail Q48. Define

$$
R = n \widehat B\widehat A - \sum_i \widehat B_i\widehat A_i, \quad
P=\lVert R\rVert_F^2, \quad Q=\lVert\widehat X R\rVert_F^2,
\quad D=(n 2^{32})^2.
$$

For equal tolerances of $1/500$, exact comparison after rounding reduces to

$$
500^2 P \leq D, \qquad
500^2 d(\widehat t P+Q) \leq D(d\widehat t+\lVert\widehat X\rVert_F^2).
$$

These are integer identities. An arithmetic circuit must additionally constrain ranges and ensure that intermediate values fit the field. The Python ablation uses arbitrary-precision integer arithmetic for both comparisons.

### 3.2 Shared computation

Concatenate the signed, weighted left factors horizontally to form $U$ and stack right factors vertically to form $V$, so that $R=UV$. With $H=VV^\top$,

$$
P=\langle U^\top U,H\rangle_F, \qquad
Q=\langle(\widehat X U)^\top(\widehat X U),H\rangle_F .
$$

Both inner products share $H$. Symmetry allows off-diagonal terms to be counted twice. The Gram dimensions grow with the sum of client and candidate ranks. The implementation also supports a direct residual path. The FFT-domain rule compares the proof domains of the two circuits and chooses the shared path on ties.

### 3.3 Candidate selection

At a given rank we search a finite family of right subspaces obtained from the leading right singular vectors of a weighted target. The weighting matrix interpolates between the identity and $G$. We include both endpoints and use fifteen bisection steps to balance the two continuous squared errors. Each projected matrix is factorized, split using square roots of singular values, rounded to Q16, and evaluated again. The joint rule minimizes the larger rounded error within this family. Failure means that the search did not return a passing candidate. It does not establish infeasibility at that rank.

The ablation selects the parameter-only and activation-only candidates from exactly the same family. All arms share each round's client updates, and only an accepted joint update advances the common trajectory. If needed, each layer can retry ranks nine through twelve. The unrestricted product mean is a one-step reference. The design estimates immediate deviations along a shared path and cannot estimate the final outcome of independently training every policy.

### 3.4 Capacity planning

A larger circuit can represent a smaller adapter by padding its factors with zeros. For a resident menu we sum compilation and setup once per deployed shape, then add generation and verification costs weighted by request counts. We distinguish measured latencies from extrapolated totals. A static menu cannot respond to changes in the rank mix after deployment. We evaluate that limitation with a separate synthetic workload and preserve failed robustness thresholds in the report.

## Evidence to accompany this draft

- [Paired backend and capacity measurements](../experiments/results/utility/paper/README.md)
- [Synthetic drift study and failed joint threshold](../experiments/results/utility/tail/README.md)
- [Matched numerical ablation protocol](../experiments/utility/ablation/README.md)

Before submission, complete the related-work comparison, formal statement and range arguments, and external reproducibility review. No priority claim is made in this draft.
