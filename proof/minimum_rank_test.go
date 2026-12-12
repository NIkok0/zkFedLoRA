package main

import (
	"strings"
	"testing"

	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
)

func TestMinimumRank(t *testing.T) {
	if rank != 4 || !packedStatementTensors || inputWidth != 64 || outputWidth != 64 {
		t.Skip("64x64 packed rank 4")
	}
	u, err := aggregationErrorForMode("low-rank", 4, 5)
	if err != nil {
		t.Fatal(err)
	}
	cs, err := frontend.Compile(curve.ScalarField(), r1cs.NewBuilder, &minimumRankCircuit{Upper: u})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("joint constraints %d", cs.GetNbConstraints())
	// Sum of products is diag(4,4,4,4,4,0,...). The best rank-4 SSE
	// is 16, and four times the rank-5 candidate is the exact target.
	var clients [4]roundAdapter
	candidate := roundAdapter{make([]int64, 5*outputWidth), make([]int64, 5*inputWidth)}
	for i := range clients {
		clients[i] = roundAdapter{make([]int64, 4*outputWidth), make([]int64, 4*inputWidth)}
	}
	for i := range 5 {
		clients[i/4].A[i%4*outputWidth+i] = 2
		clients[i/4].B[i*4+i%4] = 2
		candidate.A[i*outputWidth+i] = 1
		candidate.B[i*5+i] = 1
	}
	for _, name := range []string{"valid", "equal_gate", "zero_margin", "zero_columns", "negative_cross", "positive_cross", "out_of_range", "forged_tail", "wrong_candidate", "zero_terms", "bound_overflow"} {
		t.Run(name, func(t *testing.T) {
			output := roundAdapter{append([]int64(nil), candidate.A...), candidate.B}
			if name == "wrong_candidate" {
				output.A[0] = 0
			}
			p := aggregationErrorPlan{Version: aggregationMixedRankVersion, OutputRank: 5, RoundState: strings.Repeat("00", 32), MaxSquaredResidual: "14", CandidateDigest: hexDigest(output.digestAtRank(5))}
			for i, v := range clients {
				p.Clients = append(p.Clients, aggregationErrorClient{uint64(i + 1), hexDigest(v.digest()), 1})
			}
			upper, err := p.assignment()
			if err != nil {
				t.Fatal(err)
			}
			for i, v := range clients {
				if err := fillAggregationFactors(upper.Clients[i].A[:], upper.Clients[i].B[:], v, 4); err != nil {
					t.Fatal(err)
				}
			}
			if err := fillAggregationFactors(upper.Candidate.A, upper.Candidate.B, output, 5); err != nil {
				t.Fatal(err)
			}
			c := minimumRankCircuit{Upper: upper, Bounds: [3]frontend.Variable{15, 0, 0}}
			for i := range c.Q {
				c.Q[i] = 0
			}
			for i := range 5 {
				c.Q[i*maxDirections+i] = 1
			}
			switch name {
			case "equal_gate":
				c.Bounds[0] = 14
			case "zero_margin":
				c.Bounds[0] = 16
			case "zero_columns":
				c.Q[0] = 0
			case "negative_cross":
				c.Q[1] = -1
			case "positive_cross":
				c.Q[1] = 1
			case "out_of_range":
				c.Q[0] = 1 << 26
			case "forged_tail":
				c.Bounds[0] = 10
				c.Bounds[1] = 5
			case "zero_terms":
				c.Bounds[0] = 0
			case "bound_overflow":
				c.Bounds[0] = "18446744073709551616"
			}
			w, err := frontend.NewWitness(&c, curve.ScalarField())
			if err != nil {
				t.Fatal(err)
			}
			_, err = cs.Solve(w)
			if (err == nil) != (name == "valid") {
				t.Fatalf("unexpected solver result: %v", err)
			}
		})
	}
}
