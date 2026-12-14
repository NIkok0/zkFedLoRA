//go:build zkfed_width16 && zkfed_rank4 && zkfed_packed_statement

package main

import (
	"strconv"
	"strings"
	"testing"

	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
)

// Only the first matrix entry is nonzero. Place each client's contribution
// and the lifted candidate at the final rank coordinate of its own factor.
func TestBlockExact(t *testing.T) {
	const out = rank + 1
	for _, mode := range []string{"block-gram:0", "block-gram:-1", "block-gram:14", "block-gram:", "block-gram:01"} {
		if _, err := aggregationErrorForMode(mode, 2, out); err == nil {
			t.Fatal(mode)
		}
	}
	makeAdapter := func(r int, value int64) roundAdapter {
		a := roundAdapter{make([]int64, r*outputWidth), make([]int64, inputWidth*r)}
		a.A[(r-1)*outputWidth] = value
		a.B[r-1] = 1
		return a
	}
	must := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	for _, mode := range []string{"dense", "low-rank", "block-gram", "block-gram:1", "block-gram:4", "block-gram:5", "block-gram:13"} {
		t.Run(mode, func(t *testing.T) {
			circuit, err := aggregationErrorForMode(mode, 2, out)
			must(err)
			cs, err := frontend.Compile(curve.ScalarField(), r1cs.NewBuilder, &circuit)
			must(err)
			for _, tc := range [][3]int64{{3, -2, 0}, {3, 2, 0}, {1, 1, 1}, {-4, 7, 3}} {
				left, right, target := makeAdapter(rank, tc[0]), makeAdapter(rank, tc[1]), makeAdapter(out, tc[2])
				x := 2*tc[0] + 3*tc[1] - 5*tc[2]
				for _, threshold := range []int64{x * x, x*x - 1} {
					if threshold < 0 {
						continue
					}
					plan := aggregationErrorPlan{Version: aggregationMixedRankVersion, OutputRank: out, RoundState: strings.Repeat("00", 32), Clients: []aggregationErrorClient{{1, hexDigest(left.digest()), 2}, {2, hexDigest(right.digest()), 3}}, CandidateDigest: hexDigest(target.digestAtRank(out)), MaxSquaredResidual: strconv.FormatInt(threshold, 10)}
					c, err := plan.assignment()
					must(err)
					for i, a := range []roundAdapter{left, right} {
						must(fillAggregationFactors(c.Clients[i].A[:], c.Clients[i].B[:], a, rank))
					}
					must(fillAggregationFactors(c.Candidate.A, c.Candidate.B, target, out))
					w, err := frontend.NewWitness(&c, curve.ScalarField())
					must(err)
					_, err = cs.Solve(w)
					if (err == nil) != (threshold == x*x) {
						t.Fatalf("case %v threshold %d: %v", tc, threshold, err)
					}
				}
			}
		})
	}
}
