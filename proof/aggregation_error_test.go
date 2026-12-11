package main

import (
	"math/big"
	"strconv"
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
	clientDigest := hexDigest(adapter.digest())
	for _, count := range []int{defaultAggregationClients, maxAggregationClients} {
		t.Run(strconv.Itoa(count), func(t *testing.T) {
			clients := make([]aggregationErrorClient, count)
			for i := range clients {
				clients[i] = aggregationErrorClient{uint64(i + 1), clientDigest, weight}
			}
			entry := new(big.Int).Mul(big.NewInt(signedMin-signedMax), big.NewInt(signedMin))
			entry.Mul(entry, big.NewInt(int64(count*weight*rank)))
			norm := new(big.Int).Mul(entry, entry)
			norm.Mul(norm, big.NewInt(inputWidth*outputWidth))
			plan := aggregationErrorPlan{Version: aggregationErrorVersion, RoundState: strings.Repeat("00", 32),
				CandidateDigest: hexDigest(candidate.digest()), Clients: clients}
			checkAggregationErrorBound(t, "dense", plan, adapter, candidate, norm)
			checkAggregationErrorBound(t, "low-rank", plan, adapter, candidate, norm)
		})
	}
}

func checkAggregationErrorBound(t *testing.T, mode string, plan aggregationErrorPlan, adapter, candidate roundAdapter, norm *big.Int) {
	t.Helper()
	circuit, err := aggregationErrorForMode(mode, len(plan.Clients))
	if err != nil {
		t.Fatal(err)
	}
	cs, err := frontend.Compile(curve.ScalarField(), r1cs.NewBuilder, &circuit)
	if err != nil {
		t.Fatal(err)
	}
	solve := func(bound *big.Int) error {
		plan.MaxSquaredResidual = bound.String()
		c, err := plan.assignment()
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
		t.Fatalf("%s did not accept the exact bound: %v", mode, err)
	}
	if err := solve(new(big.Int).Sub(norm, big.NewInt(1))); err == nil {
		t.Fatalf("%s accepted a bound below the integer residual", mode)
	}
}
