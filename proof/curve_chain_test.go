//go:build zkfed_width64 && zkfed_rank5 && zkfed_packed_statement

package main

import (
	"fmt"
	"math/big"
	"os"
	"testing"
	"time"

	"github.com/consensys/gnark-crypto/ecc"
	fr377 "github.com/consensys/gnark-crypto/ecc/bls12-377/fr"
	hash377 "github.com/consensys/gnark-crypto/ecc/bls12-377/fr/poseidon2"
	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
	rec "github.com/consensys/gnark/std/recursion/groth16"
)

var inner292 = ecc.BLS12_377
var outer292 = ecc.BW6_761

func hashAdapter377(x roundAdapter) fr377.Element {
	h := hash377.NewHasher()
	h.WriteElements(fr377.NewElement(statementAdapterDomain))
	// The packed unsigned limbs are at most 224 bits in both fields.
	for _, v := range append(nativeStatementTensor(x.A, rank, outputWidth), nativeStatementTensor(x.B, inputWidth, rank)...) {
		var limb fr377.Element
		b := v.Bytes()
		limb.SetBytes(b[:])
		h.WriteElements(limb)
	}
	return h.SumDigest()
}

func assignment377(t *testing.T, i int) aggregationErrorCircuit {
	t.Helper()
	check := func(e error) {
		if e != nil {
			t.Fatal(e)
		}
	}
	node := fmt.Sprintf("%d-v_proj-%d", 2+i/5, i%5)
	plan, c, err := loadAggregationErrorPlan(node + ".plan")
	check(err)
	c.LowRank = true
	var w aggregationErrorWitness
	check(readRoundJSON(node+".private", 1<<20, &w))
	if len(w.Clients) != 4 || len(plan.Clients) != 4 || plan.OutputRank != 0 {
		t.Fatal("shape")
	}
	state, err := canonicalDigest(plan.RoundState)
	check(err)
	h := hash377.NewHasher()
	for _, v := range aggregationErrorHashShape(4, rank) {
		h.WriteElements(fr377.NewElement(v))
	}
	for j := 0; j < 2; j++ {
		var x fr377.Element
		x.SetBytes(state[j*16 : (j+1)*16])
		c.RoundState[j] = x
		h.WriteElements(x)
	}
	for j, x := range w.Clients {
		check(fillAggregationFactors(c.Clients[j].A[:], c.Clients[j].B[:], x, rank))
		ref := plan.Clients[j]
		if hexDigest(x.digestAtRank(rank)) != ref.AdapterDigest {
			t.Fatal("BN254 input mismatch")
		}
		h.WriteElements(fr377.NewElement(ref.ID), fr377.NewElement(ref.Weight), hashAdapter377(x))
	}
	check(fillAggregationFactors(c.Candidate.A, c.Candidate.B, w.Candidate, rank))
	if hexDigest(w.Candidate.digestAtRank(rank)) != plan.CandidateDigest {
		t.Fatal("BN254 candidate mismatch")
	}
	var bound fr377.Element
	bound.SetBigInt(c.Threshold.(*big.Int))
	h.WriteElements(hashAdapter377(w.Candidate), bound)
	c.Authorization = h.SumDigest()
	return c
}

func TestInner292(t *testing.T) {
	if os.Getenv("CHAIN292") != "inner" {
		t.Skip("offline")
	}
	check := func(e error) {
		if e != nil {
			t.Fatal(e)
		}
	}
	n := 5
	if os.Getenv("SCALE293") == "10" {
		n = 10
	}
	if os.Getenv("SCALE293") == "32" {
		n = 32
	}
	a := make([]aggregationErrorCircuit, n)
	auth := make([]string, n)
	seen := map[string]bool{}
	for i := range a {
		a[i] = assignment377(t, i)
		x := a[i].Authorization.(fr377.Element)
		auth[i] = x.String()
		if seen[auth[i]] {
			t.Fatal("duplicate authorization")
		}
		seen[auth[i]] = true
	}
	fmt.Println(5*n, "adapter references matched")
	c, err := aggregationErrorForMode("low-rank", 4, 5)
	check(err)
	field := inner292.ScalarField()
	cs, err := frontend.Compile(field, r1cs.NewBuilder, &c)
	check(err)
	fmt.Println("inner constraints", cs.GetNbConstraints())
	w, err := frontend.NewWitness(&a[0], field)
	check(err)
	check(cs.IsSolved(w))
	start := time.Now()
	pk, vk, err := groth16.Setup(cs)
	check(err)
	fmt.Println("inner setup", time.Since(start))
	check(save("inner.vk", vk))
	for i := range a {
		w, err := frontend.NewWitness(&a[i], field)
		check(err)
		start = time.Now()
		p, err := groth16.Prove(cs, pk, w, rec.GetNativeProverOptions(outer292.ScalarField(), field))
		check(err)
		fmt.Println("inner prove", i, time.Since(start))
		pub, err := w.Public()
		check(err)
		check(groth16.Verify(p, vk, pub, rec.GetNativeVerifierOptions(outer292.ScalarField(), field)))
		check(save(fmt.Sprintf("inner%d.proof", i), p))
	}
	check(saveFixtureJSON("auth.json", auth))
}
