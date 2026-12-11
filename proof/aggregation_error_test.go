package main

import (
	"math/big"
	"strings"
	"testing"

	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
)

func TestAggregationErrorAtSignedRangeBoundary(t *testing.T) {
	if !packedStatementTensors {
		t.Skip("packed-statement aggregation circuit")
	}
	const signedMin = -(1 << 31)
	const signedMax = (1 << 31) - 1
	const weight = (1 << aggregationWeightBits) - 1
	adapter := roundAdapter{make([]int64, rank*outputWidth), make([]int64, inputWidth*rank)}
	candidate := roundAdapter{make([]int64, rank*outputWidth), make([]int64, inputWidth*rank)}
	for i := range adapter.A {
		adapter.A[i], candidate.A[i] = signedMin, signedMin
	}
	for i := range adapter.B {
		adapter.B[i], candidate.B[i] = signedMin, signedMax
	}
	entry := new(big.Int).Mul(big.NewInt(signedMin-signedMax), big.NewInt(signedMin))
	entry.Mul(entry, big.NewInt(2*weight*rank))
	norm := new(big.Int).Mul(entry, entry)
	norm.Mul(norm, big.NewInt(inputWidth*outputWidth))
	for _, lowRank := range []bool{false, true} {
		cs, err := frontend.Compile(curve.ScalarField(), r1cs.NewBuilder, &aggregationErrorCircuit{LowRank: lowRank})
		if err != nil {
			t.Fatal(err)
		}
		solve := func(bound *big.Int) error {
			p := aggregationErrorPlan{Version: aggregationErrorVersion, RoundState: strings.Repeat("00", 32),
				CandidateDigest: hexDigest(candidate.digest()), MaxSquaredResidual: bound.String(),
				Clients: []aggregationErrorClient{{1, hexDigest(adapter.digest()), weight}, {2, hexDigest(adapter.digest()), weight}}}
			c, err := p.assignment()
			if err != nil {
				return err
			}
			for i := range c.Clients {
				if err := fillAggregationFactors(&c.Clients[i], adapter); err != nil {
					return err
				}
			}
			if err := fillAggregationFactors(&c.Candidate, candidate); err != nil {
				return err
			}
			input, err := frontend.NewWitness(&c, curve.ScalarField())
			if err != nil {
				return err
			}
			_, err = cs.Solve(input)
			return err
		}
		if err := solve(norm); err != nil {
			t.Fatalf("low-rank=%v did not accept the exact bound: %v", lowRank, err)
		}
		if err := solve(new(big.Int).Sub(norm, big.NewInt(1))); err == nil {
			t.Fatalf("low-rank=%v accepted a bound below the integer residual", lowRank)
		}
	}
}
