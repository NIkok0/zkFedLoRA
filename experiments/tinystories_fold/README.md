# P2.1 Joint matrix proofs with folded hidden openings

Run `python experiments/tinystories_fold/summarize.py` to check the public records and rebuild the summary and projection. Run `bash experiments/tinystories_fold/replay.sh ARCHIVE_ROOT` to overwrite the measurements using the same private witness tree as the tinystories_bundle experiment. Run `cd proof && go test ./opening -run '^TestFoldFrames$'` for small public fixtures.

## Scope and implementation

NewFoldedLayout is opt-in. Both variants use the same joint matrix graph, inputs, exact tensor commitments and blinding factors within each pair. A distinct Fiat–Shamir domain separates modes. Their relation challenges and subsequent evaluation commitments therefore differ. Both open the same underlying matrix products. The existing linked decoder remains unchanged.

The implementation reduces each tensor's own evaluation claims to a public coefficient vector and a hidden scalar commitment. A separate row challenge weights both. The vector commitment bases share prefixes. Short witness rows are extended with zeros and their corresponding public suffixes receive powers of a fresh challenge to test this extension.

For each pair of secret rows a, c and public rows b, d, fold to a + x c and b + d/x. Their inner product is the old sum plus ⟨a,d⟩/x + x⟨c,b⟩. Before deriving x, commit with fresh blinds to the two cross sums across all pairs. The verifier updates the target commitment using the same coefficients. Carry an odd row unchanged. Ten rows become five, three, two and finally one. The wire carries eight compressed G1 commitments (256 bytes) and one 512-element hidden opening (772 bytes).

This prototype has no formal knowledge soundness or zero-knowledge proof for the composed protocol. In particular the folding extraction argument, suffix test and transcript composition require review. Mutation tests only cover the specified cases. No production or novelty claim is implied.

## Measurement

The six pairs per rank use the same TinyStories value-projection samples as tinystories_bundle. Exclude one warmup pair per rank. Alternate order, use GOMAXPROCS=8 and time each stage on a shared host. The same measured commitment duration is charged once to each side of a pair. Total includes commitment, relations and openings. It excludes setup, witness construction, verification, linked bridge and arithmetic proof. Speedups are medians of paired Joint/Fold ratios. The IPA substage counters cover the terminal IPA only. Each positive proof must verify and its last-bit mutation and alternate-policy verification must fail. Each folded proof must also fail after swapping the first two cross commitments.

The projection replaces only the matrix bytes in the two archived 128-bundle transcripts. It assumes fixed non-matrix lengths. Neither Joint nor Fold has been rerun here as a full linked training chain. No model quality or training time measurement is inferred.
