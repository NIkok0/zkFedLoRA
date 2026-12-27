//go:build zkfed_packed_statement && (zkfed_width64 || zkfed_width128 || zkfed_width256)

package main

import (
	"bytes"
	"encoding/json"
	"github.com/consensys/gnark/backend/groth16"
	bn "github.com/consensys/gnark/backend/groth16/bn254"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
	"math/bits"
	"os"
	"strconv"
	"testing"
	"time"
)

func TestGrid335(t *testing.T) {
	path := os.Getenv("GRID335")
	if path == "" {
		t.Skip()
	}
	n, e := strconv.Atoi(os.Getenv("SCALE_CLIENTS"))
	scaleMust(t, e)
	mode := os.Getenv("MODE335")
	if mode != "dense" && mode != "shared" {
		t.Fatal("mode")
	}
	b, e := newAggregationErrorCircuit(n, rank)
	scaleMust(t, e)
	start := time.Now()
	cs, e := frontend.Compile(curve.ScalarField(), r1cs.NewBuilder, &committedActivation{Base: b, Dense: mode == "dense", BatchFactors: true})
	scaleMust(t, e)
	count := cs.GetNbConstraints()
	domain := uint64(1) << bits.Len(uint(count-1))
	row := map[string]any{"width": inputWidth, "rank": rank, "clients": n, "mode": mode, "constraints": count, "domain": domain, "compile_s": time.Since(start).Seconds()}
	flush := func() {
		v, e := json.Marshal(row)
		scaleMust(t, e)
		scaleMust(t, os.WriteFile(path+".tmp", append(v, 10), 0600))
		scaleMust(t, os.Rename(path+".tmp", path))
	}
	if os.Getenv("PROVE335") != "1" {
		a := scaleSample(t, n, 0)
		full, e := frontend.NewWitness(&a, curve.ScalarField())
		scaleMust(t, e)
		start = time.Now()
		_, e = cs.Solve(full)
		scaleMust(t, e)
		row["solve_s"] = time.Since(start).Seconds()
		flush()
		return
	}
	start = time.Now()
	pk, vk, e := groth16.Setup(cs)
	scaleMust(t, e)
	row["setup_s"] = time.Since(start).Seconds()
	if pk.(*bn.ProvingKey).Domain.Cardinality != domain {
		t.Fatal("domain")
	}
	var trials []map[string]any
	for j := 0; j <= 4; j++ {
		a := scaleSample(t, n, j)
		full, e := frontend.NewWitness(&a, curve.ScalarField())
		scaleMust(t, e)
		pub, e := full.Public()
		scaleMust(t, e)
		start = time.Now()
		proof, e := groth16.Prove(cs, pk, full)
		scaleMust(t, e)
		gen := time.Since(start).Seconds() * 1000
		var buf bytes.Buffer
		_, e = proof.WriteTo(&buf)
		scaleMust(t, e)
		size := buf.Len()
		got := groth16.NewProof(curve)
		_, e = got.ReadFrom(&buf)
		scaleMust(t, e)
		start = time.Now()
		scaleMust(t, groth16.Verify(got, vk, pub))
		trials = append(trials, map[string]any{"verified": true, "trial": j, "prove_ms": gen, "verify_ms": time.Since(start).Seconds() * 1000, "proof_bytes": size})
	}
	row["trials"] = trials
	flush()
}
