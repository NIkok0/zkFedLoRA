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
	for i := range adapter.A {
		adapter.A[i] = signedMin
	}
	for i := range adapter.B {
		adapter.B[i] = signedMin
	}
	clientDigest := hexDigest(adapter.digest())
	counts := []int{defaultAggregationClients, 8, 16}
	// Keep the maximum-client Gram boundary test on its small designated build.
	if inputWidth == 16 && rank == 2 {
		counts = append(counts, maxAggregationClients)
	}
	for _, count := range counts {
		t.Run(strconv.Itoa(count), func(t *testing.T) {
			clients := make([]aggregationErrorClient, count)
			for i := range clients {
				clients[i] = aggregationErrorClient{uint64(i + 1), clientDigest, weight}
			}
			for _, outputRank := range []int{rank, rank + 1} {
				if !validOutputRank(outputRank) {
					continue
				}
				candidate := roundAdapter{make([]int64, outputRank*outputWidth), make([]int64, inputWidth*outputRank)}
				for i := range candidate.A {
					candidate.A[i] = signedMin
				}
				for i := range candidate.B {
					candidate.B[i] = signedMax
				}
				offset := int64(signedMin)*rank - int64(signedMax)*int64(outputRank)
				entry := new(big.Int).Mul(big.NewInt(offset), big.NewInt(signedMin))
				entry.Mul(entry, big.NewInt(int64(count*weight)))
				norm := new(big.Int).Mul(entry, entry)
				norm.Mul(norm, big.NewInt(inputWidth*outputWidth))
				plan := aggregationErrorPlan{Version: aggregationErrorVersion, RoundState: strings.Repeat("00", 32),
					CandidateDigest: hexDigest(candidate.digestAtRank(outputRank)), Clients: clients}
				if outputRank != rank {
					plan.Version, plan.OutputRank = aggregationMixedRankVersion, outputRank
				}
				checkAggregationErrorBound(t, "dense", plan, adapter, candidate, norm, outputRank)
				checkAggregationErrorBound(t, "low-rank", plan, adapter, candidate, norm, outputRank)
			}
		})
	}
}

func checkAggregationErrorBound(t *testing.T, mode string, plan aggregationErrorPlan, adapter, candidate roundAdapter, norm *big.Int, outputRank int) {
	t.Helper()
	circuit, err := aggregationErrorForMode(mode, len(plan.Clients), outputRank)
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
			if err := fillAggregationFactors(c.Clients[i].A[:], c.Clients[i].B[:], adapter, rank); err != nil {
				return err
			}
		}
		if err := fillAggregationFactors(c.Candidate.A, c.Candidate.B, candidate, outputRank); err != nil {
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
