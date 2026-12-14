//go:build zkfed_width32 && zkfed_rank4 && zkfed_packed_statement

package main

import (
	"bytes"
	"fmt"
	"os"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
)

func TestAdaptiveTiming(t *testing.T) {
	if os.Getenv("TIMING_RUN") != "1" {
		t.Skip("opt-in Groth16 timing")
	}
	must := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	for n := 5; n <= 8; n++ {
		var provers [2]groth16Prover
		var keys [2]groth16.VerifyingKey
		var setupMS [2]int64
		modes := [2]string{"dense", "low-rank"}
		for i, mode := range modes {
			c, err := aggregationErrorForMode(mode, n, rank)
			must(err)
			cs, err := frontend.Compile(curve.ScalarField(), r1cs.NewBuilder, &c)
			must(err)
			start := time.Now()
			pk, vk, err := groth16.Setup(cs)
			must(err)
			setupMS[i] = time.Since(start).Milliseconds()
			provers[i] = groth16Prover{cs: cs, pk: pk}
			keys[i] = vk
		}
		for trial := 0; trial <= 10; trial++ {
			clients, target, sse := clientScaleInput(n, trial)
			plan := aggregationErrorPlan{Version: aggregationErrorVersion, RoundState: strings.Repeat("00", 32), CandidateDigest: hexDigest(target.digest()), MaxSquaredResidual: strconv.FormatInt(sse, 10)}
			for j, x := range clients {
				plan.Clients = append(plan.Clients, aggregationErrorClient{uint64(j + 1), hexDigest(x.digest()), 1})
			}
			build := func() aggregationErrorCircuit {
				c, err := plan.assignment()
				must(err)
				for j, x := range clients {
					must(fillAggregationFactors(c.Clients[j].A[:], c.Clients[j].B[:], x, rank))
				}
				must(fillAggregationFactors(c.Candidate.A, c.Candidate.B, target, rank))
				return c
			}
			c := build()
			w, err := frontend.NewWitness(&c, curve.ScalarField())
			must(err)
			pub, err := w.Public()
			must(err)
			plan.MaxSquaredResidual = strconv.FormatInt(sse-1, 10)
			bad := build()
			below, err := frontend.NewWitness(&bad, curve.ScalarField())
			must(err)
			start := time.Now()
			choice, err := selectAggregation(inputWidth, outputWidth, n, rank, rank)
			selectorNS := time.Since(start).Nanoseconds()
			must(err)
			for pos := 0; pos < 2; pos++ {
				i := (trial + pos + n) % 2
				p := provers[i]
				start = time.Now()
				proof, err := groth16.Prove(p.cs, p.pk, w)
				elapsed := time.Since(start)
				must(err)
				start = time.Now()
				err = groth16.Verify(proof, keys[i], pub)
				verify := time.Since(start)
				must(err)
				if groth16.Verify(proof, keys[1-i], pub) == nil {
					t.Fatal("accepted other circuit key")
				}
				if _, err := p.cs.Solve(below); err == nil {
					t.Fatal("accepted threshold minus one")
				}
				var buf bytes.Buffer
				_, err = proof.WriteTo(&buf)
				must(err)
				if trial > 0 {
					fmt.Printf("TIME,%d,%d,%d,%d,%s,%s,%d,%d,%d,%d,%d,%d\n", n, trial, pos, sse, modes[i], choice.Mode, selectorNS, setupMS[i], p.cs.GetNbConstraints(), elapsed.Microseconds(), verify.Microseconds(), buf.Len())
				}
			}
		}
	}
}
