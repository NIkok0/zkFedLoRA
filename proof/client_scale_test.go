//go:build zkfed_width64 && zkfed_rank4 && zkfed_packed_statement

package main

import (
	"bytes"
	"fmt"
	"math/rand"
	"os"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/backend/witness"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
)

// Small signed inputs keep the independent dense oracle within int64.
func clientScaleInput(count, trial int) ([]roundAdapter, roundAdapter, int64) {
	rng := rand.New(rand.NewSource(20261214 + int64(trial)))
	makeAdapter := func() roundAdapter {
		a := roundAdapter{make([]int64, rank*outputWidth), make([]int64, inputWidth*rank)}
		for _, v := range [][]int64{a.A, a.B} {
			for i := range v {
				v[i] = rng.Int63n(257) - 128
			}
		}
		return a
	}
	target := makeAdapter()
	clients := make([]roundAdapter, count)
	for i := range clients {
		clients[i] = makeAdapter()
	}
	var sse int64
	for i := 0; i < inputWidth; i++ {
		for j := 0; j < outputWidth; j++ {
			var entry int64
			for _, c := range clients {
				for k := 0; k < rank; k++ {
					entry += c.B[i*rank+k]*c.A[k*outputWidth+j] - target.B[i*rank+k]*target.A[k*outputWidth+j]
				}
			}
			sse += entry * entry
		}
	}
	return clients, target, sse
}

func TestClientScale(t *testing.T) {
	if os.Getenv("SCALE_RUN") != "1" {
		t.Skip("opt-in Groth16 setup")
	}
	must := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	if _, err := newAggregationErrorCircuit(17, rank); err == nil {
		t.Fatal("invalid client count")
	}
	for i, count := range []int{2, 4, 8, 16} {
		if only := os.Getenv("SCALE_CLIENTS"); only != "" && only != strconv.Itoa(count) {
			continue
		}
		for pos := 0; pos < 2; pos++ {
			mode := []string{"dense", "low-rank"}[(i+pos)%2]
			circuit, err := aggregationErrorForMode(mode, count, rank)
			must(err)
			cs, err := frontend.Compile(curve.ScalarField(), r1cs.NewBuilder, &circuit)
			must(err)
			start := time.Now()
			pk, vk, err := groth16.Setup(cs)
			must(err)
			setup := time.Since(start)
			for trial := 0; trial <= 3; trial++ {
				clients, target, sse := clientScaleInput(count, trial)
				build := func(bound int64) witness.Witness {
					plan := aggregationErrorPlan{Version: aggregationErrorVersion, RoundState: strings.Repeat("00", 32), CandidateDigest: hexDigest(target.digest()), MaxSquaredResidual: strconv.FormatInt(bound, 10)}
					for j, a := range clients {
						plan.Clients = append(plan.Clients, aggregationErrorClient{uint64(j + 1), hexDigest(a.digest()), 1})
					}
					c, err := plan.assignment()
					must(err)
					c.LowRank = circuit.LowRank
					for j, a := range clients {
						must(fillAggregationFactors(c.Clients[j].A[:], c.Clients[j].B[:], a, rank))
					}
					must(fillAggregationFactors(c.Candidate.A, c.Candidate.B, target, rank))
					w, err := frontend.NewWitness(&c, curve.ScalarField())
					must(err)
					return w
				}
				w := build(sse)
				pub, err := w.Public()
				must(err)
				start = time.Now()
				proof, err := groth16.Prove(cs, pk, w)
				must(err)
				prove := time.Since(start)
				var buf bytes.Buffer
				_, err = proof.WriteTo(&buf)
				must(err)
				start = time.Now()
				must(groth16.Verify(proof, vk, pub))
				verify := time.Since(start)
				bad := build(sse - 1)
				if _, err := cs.Solve(bad); err == nil {
					t.Fatal("accepted too small threshold")
				}
				wrong, err := bad.Public()
				must(err)
				if groth16.Verify(proof, vk, wrong) == nil {
					t.Fatal("wrong public authorization")
				}
				if trial > 0 {
					fmt.Printf("AGG,%d,%s,%d,%d,%d,%d,%d,%d,%d\n", count, mode, trial, sse, cs.GetNbConstraints(), buf.Len(), setup.Milliseconds(), prove.Microseconds(), verify.Microseconds())
				}
			}
		}
	}
}

// Measure both sides of the predicted transition at K = (clients+1)*rank.
// Only the residual norm changes between modes.
func TestGramCrossover(t *testing.T) {
	if os.Getenv("SCALE_RUN") != "1" {
		t.Skip("opt-in R1CS count")
	}
	for _, n := range []int{14, 15} {
		var counts [2]int
		for k, mode := range []string{"dense", "low-rank"} {
			circuit, err := aggregationErrorForMode(mode, n, rank)
			if err != nil {
				t.Fatal(err)
			}
			cs, err := frontend.Compile(curve.ScalarField(), r1cs.NewBuilder, &circuit)
			if err != nil {
				t.Fatal(err)
			}
			counts[k] = cs.GetNbConstraints()
		}
		inner := (n + 1) * rank
		diff := (inner + 1) * (inputWidth*outputWidth - (inputWidth+outputWidth+1)*inner/2)
		if (counts[0]-counts[1])*diff <= 0 {
			t.Fatalf("unexpected difference %v vs %d", counts, diff)
		}
		fmt.Printf("CROSS,%d,%d,%d\n", n, counts[0], counts[1])
	}
}
