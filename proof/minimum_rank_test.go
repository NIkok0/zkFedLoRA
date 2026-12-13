package main

import (
	"fmt"
	"strconv"
	"strings"
	"testing"

	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
)

func TestMinimumRank(t *testing.T) {
	if (rank != 4 && rank != 5 && rank != 8) || !packedStatementTensors || inputWidth != outputWidth || inputWidth < 64 || inputWidth > 512 {
		t.Skip("wide packed rank 4, 5 or 8")
	}
	for _, clients := range []int{4, 8} {
		t.Run(fmt.Sprintf("clients%d", clients), func(t *testing.T) { testMinimumClients(t, clients) })
	}
}

func testMinimumClients(t *testing.T, count int) {
	u, err := aggregationErrorForMode("low-rank", count, minimumOutputRank)
	if err != nil {
		t.Fatal(err)
	}
	cs, err := frontend.Compile(curve.ScalarField(), r1cs.NewBuilder, &minimumRankCircuit{Upper: u})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("joint constraints %d", cs.GetNbConstraints())
	// Sum of products is count*I on minimumOutputRank directions. The best SSE at one less rank
	// is count^2, and count times the candidate is the exact target.
	clients := make([]roundAdapter, count)
	limit := count*count - 2
	candidate := roundAdapter{make([]int64, minimumOutputRank*outputWidth), make([]int64, minimumOutputRank*inputWidth)}
	for i := range clients {
		clients[i] = roundAdapter{make([]int64, rank*outputWidth), make([]int64, rank*inputWidth)}
	}
	for i := range minimumOutputRank {
		clients[count-1-i/rank].A[i%rank*outputWidth+i] = 2
		clients[count-1-i/rank].B[i*rank+i%rank] = int64(count / 2)
		candidate.A[i*outputWidth+i] = 1
		candidate.B[i*minimumOutputRank+i] = 1
	}
	for _, name := range []string{"valid", "equal_gate", "zero_margin", "zero_columns", "negative_cross", "positive_cross", "out_of_range", "forged_tail", "wrong_candidate", "nonunit", "zero_terms", "bound_overflow"} {
		t.Run(name, func(t *testing.T) {
			output := roundAdapter{append([]int64(nil), candidate.A...), candidate.B}
			if name == "wrong_candidate" {
				output.A[0] = 0
			}
			p := aggregationErrorPlan{Version: aggregationMixedRankVersion, OutputRank: minimumOutputRank, RoundState: strings.Repeat("00", 32), MaxSquaredResidual: strconv.Itoa(limit), CandidateDigest: hexDigest(output.digestAtRank(minimumOutputRank))}
			if minimumOutputRank == rank {
				p.Version = aggregationErrorVersion
				p.OutputRank = 0
			}
			for i, v := range clients {
				p.Clients = append(p.Clients, aggregationErrorClient{uint64(i + 1), hexDigest(v.digest()), 1})
			}
			// The first client is zero, so changing its weight leaves M fixed.
			// The candidate error becomes just minimumOutputRank, within budget.
			// Rehash the plan so only the unit-weight requirement can reject it.
			if name == "nonunit" {
				p.Clients[0].Weight = 2
			}
			upper, err := p.assignment()
			if err != nil {
				t.Fatal(err)
			}
			for i, v := range clients {
				if err := fillAggregationFactors(upper.Clients[i].A[:], upper.Clients[i].B[:], v, rank); err != nil {
					t.Fatal(err)
				}
			}
			if err := fillAggregationFactors(upper.Candidate.A, upper.Candidate.B, output, minimumOutputRank); err != nil {
				t.Fatal(err)
			}
			c := minimumRankCircuit{Upper: upper}
			for i := range c.Bounds {
				c.Bounds[i] = 0
			}
			c.Bounds[0] = limit + 1
			for i := range c.Q {
				c.Q[i] = 0
			}
			for i := range minimumOutputRank {
				c.Q[i*maxDirections+i] = 1
			}
			switch name {
			case "equal_gate":
				c.Bounds[0] = limit
			case "zero_margin":
				c.Bounds[0] = limit + 2
			case "zero_columns":
				c.Q[0] = 0
			case "negative_cross":
				c.Q[1] = -1
			case "positive_cross":
				c.Q[1] = 1
			case "out_of_range":
				c.Q[0] = 1 << 26
			case "forged_tail":
				c.Bounds[0] = limit - 4
				if minimumTerms > 1 {
					copy(c.Bounds[1:], []frontend.Variable{5})
				}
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
