//go:build linux && zkfed_width64 && zkfed_rank4 && zkfed_packed_statement

package main

import (
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/consensys/gnark/backend/groth16"
	bn "github.com/consensys/gnark/backend/groth16/bn254"
	"github.com/consensys/gnark/frontend"
	"zkfedlora/proof/internal/processmetrics"
)

// Each invocation loads exactly one setup. The process high-water mark therefore
// includes resident keys and witness/proof buffers but excludes key generation.
func TestBlockWorker(t *testing.T) {
	root := os.Getenv("BLOCK_ROOT")
	if root == "" {
		t.Skip("opt-in resident benchmark")
	}
	must := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	n, err := strconv.Atoi(os.Getenv("BLOCK_N"))
	must(err)
	rep, err := strconv.Atoi(os.Getenv("BLOCK_REP"))
	must(err)
	mode := os.Getenv("BLOCK_MODE")
	dir := filepath.Join(root, fmt.Sprintf("%d-%s", n, mode))
	p, err := loadGroth16Prover(dir, nil)
	must(err)
	vk, err := loadGroth16Key(filepath.Join(dir, "vk.bin"))
	must(err)
	rss := func() uint64 { v, err := processmetrics.PeakRSSKiB(); must(err); return v }
	loaded := rss()
	var last aggregationErrorCircuit
	for trial := 0; trial <= 3; trial++ {
		seed := 27400 + 10*rep + trial
		clients, target, sse := clientScaleInput(n, seed)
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
		start := time.Now()
		proof, err := groth16.Prove(p.cs, p.pk, w)
		elapsed := time.Since(start)
		must(err)
		start = time.Now()
		err = groth16.Verify(proof, vk, pub)
		verify := time.Since(start)
		must(err)
		var buf bytes.Buffer
		_, err = proof.WriteTo(&buf)
		must(err)
		if trial > 0 {
			fmt.Printf("BLOCK,%d,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d\n", n, mode, rep, trial, seed, sse, p.cs.GetNbConstraints(), p.pk.(*bn.ProvingKey).Domain.Cardinality, buf.Len(), elapsed.Microseconds(), verify.Microseconds(), loaded, rss())
		}
		if trial == 3 {
			plan.MaxSquaredResidual = strconv.FormatInt(sse-1, 10)
			last = build()
			bad, err := frontend.NewWitness(&last, curve.ScalarField(), frontend.PublicOnly())
			must(err)
			if groth16.Verify(proof, vk, bad) == nil {
				t.Fatal("accepted altered public threshold")
			}
		}
	}
	below, err := frontend.NewWitness(&last, curve.ScalarField())
	must(err)
	if _, err := p.cs.Solve(below); err == nil {
		t.Fatal("accepted threshold below SSE")
	}
}
