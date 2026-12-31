//go:build zkfed_packed_statement && (zkfed_width64 || zkfed_width128)

package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"math/bits"
	"os"
	"strconv"
	"syscall"
	"testing"
	"time"

	"github.com/consensys/gnark/backend/groth16"
	bn "github.com/consensys/gnark/backend/groth16/bn254"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
)

func TestThreeArms(t *testing.T) {
	file := os.Getenv("THREE_LOG")
	if file == "" {
		t.Skip()
	}
	n, e := strconv.Atoi(os.Getenv("THREE_CLIENTS"))
	scaleMust(t, e)
	var order [][]int
	scaleMust(t, json.Unmarshal([]byte(os.Getenv("THREE_ORDER")), &order))
	names := []string{"dense", "separate", "shared"}
	ps := make([]groth16Prover, 3)
	vs := make([]groth16.VerifyingKey, 3)
	var shapes, rows []map[string]any
	peak := func() int64 {
		var st syscall.Rusage
		scaleMust(t, syscall.Getrusage(syscall.RUSAGE_SELF, &st))
		return st.Maxrss
	}
	save := func() {
		record := map[string]any{"width": inputWidth, "capacity": rank, "clients": n, "order": order, "circuits": shapes, "trials": rows, "peak_rss_kib": peak()}
		data, err := json.Marshal(record)
		scaleMust(t, err)
		scaleMust(t, os.WriteFile(file+".new", append(data, 10), 0600))
		scaleMust(t, os.Rename(file+".new", file))
	}
	for i, name := range names {
		b, err := newAggregationErrorCircuit(n, rank)
		scaleMust(t, err)
		c := committedActivation{Base: b, Dense: i == 0, Separate: i == 1, BatchFactors: true}
		start := time.Now()
		cs, err := frontend.Compile(curve.ScalarField(), r1cs.NewBuilder, &c)
		scaleMust(t, err)
		compile := time.Since(start).Seconds()
		count := cs.GetNbConstraints()
		domain := uint64(1) << bits.Len(uint(count-1))
		t.Log("compiled", name, count, domain)
		start = time.Now()
		pk, vk, err := groth16.Setup(cs)
		scaleMust(t, err)
		setup := time.Since(start).Seconds()
		if pk.(*bn.ProvingKey).Domain.Cardinality != domain {
			t.Fatal("domain")
		}
		ps[i] = groth16Prover{cs, pk}
		vs[i] = vk
		shapes = append(shapes, map[string]any{"arm": name, "compile_s": compile, "setup_s": setup, "constraints": count, "domain": domain})
		save()
		t.Log("setup", name, setup)
	}
	for j, permutation := range order {
		a := scaleSample(t, n, 5000+j)
		full, err := frontend.NewWitness(&a, curve.ScalarField())
		scaleMust(t, err)
		pub, err := full.Public()
		scaleMust(t, err)
		var public bytes.Buffer
		_, err = pub.WriteTo(&public)
		scaleMust(t, err)
		for pos, i := range permutation {
			start := time.Now()
			p, err := groth16.Prove(ps[i].cs, ps[i].pk, full)
			scaleMust(t, err)
			prove := time.Since(start).Seconds() * 1000
			var buf bytes.Buffer
			_, err = p.WriteTo(&buf)
			scaleMust(t, err)
			size := buf.Len()
			got := groth16.NewProof(curve)
			_, err = got.ReadFrom(&buf)
			scaleMust(t, err)
			start = time.Now()
			scaleMust(t, groth16.Verify(got, vs[i], pub))
			verify := time.Since(start).Seconds() * 1000
			if groth16.Verify(got, vs[(i+1)%3], pub) == nil {
				t.Fatal("wrong key")
			}
			rows = append(rows, map[string]any{"trial": j, "position": pos, "arm": names[i], "prove_ms": prove, "verify_ms": verify, "verified": true, "wrong_key_rejected": true, "proof_bytes": size, "public_sha256": fmt.Sprintf("%x", sha256.Sum256(public.Bytes()))})
			save()
		}
		t.Log("verified triple", j)
	}
}
