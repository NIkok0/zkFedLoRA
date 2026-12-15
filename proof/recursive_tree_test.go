//go:build zkfed_width64 && zkfed_rank5 && zkfed_packed_statement

package main

import (
	"bytes"
	"fmt"
	"os"
	"testing"
	"time"

	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
	sw "github.com/consensys/gnark/std/algebra/emulated/sw_bn254"
	"github.com/consensys/gnark/std/math/emulated"
	rec "github.com/consensys/gnark/std/recursion/groth16"
	"zkfedlora/proof/internal/processmetrics"
)

type treeProof = rec.Proof[sw.G1Affine, sw.G2Affine]
type recursiveTree struct {
	Auth  [5]frontend.Variable `gnark:",public"`
	Proof [5]treeProof
	Key   rec.VerifyingKey[sw.G1Affine, sw.G2Affine, sw.GTEl] `gnark:"-"`
}

func (c *recursiveTree) Define(api frontend.API) error {
	v, err := rec.NewVerifier[sw.ScalarField, sw.G1Affine, sw.G2Affine, sw.GTEl](api)
	if err != nil {
		return err
	}
	f, err := emulated.NewField[sw.ScalarField](api)
	if err != nil {
		return err
	}
	for i := range c.Proof {
		x := f.FromBits(api.ToBinary(c.Auth[i])...)
		w := rec.Witness[sw.ScalarField]{Public: []emulated.Element[sw.ScalarField]{*x}}
		if err = v.AssertProof(c.Key, c.Proof[i], w, rec.WithSubgroupCheck()); err != nil {
			return err
		}
	}
	return nil
}

func TestRecursiveTree(t *testing.T) {
	mode := os.Getenv("RECURSIVE_TREE")
	if mode == "bench" {
		t.Skip("run TestTreeVerificationCost")
	}
	if mode == "" {
		t.Skip("offline experiment")
	}
	check := func(e error) {
		if e != nil {
			t.Fatal(e)
		}
	}
	var a recursiveTree
	key, err := loadGroth16Key("inner.vk")
	check(err)
	a.Key, err = rec.ValueOfVerifyingKeyFixed[sw.G1Affine, sw.G2Affine, sw.GTEl](key)
	check(err)
	var native time.Duration
	for i := range a.Auth {
		node := fmt.Sprintf("2-v_proj-%d", i)
		_, c, err := loadAggregationErrorPlan(node + ".plan")
		check(err)
		a.Auth[i] = c.Authorization
		if mode == "verify" {
			continue
		}
		raw, err := os.ReadFile(node + ".proof")
		check(err)
		start := time.Now()
		check(verifyGroth16WithKey(key, &c, raw))
		native += time.Since(start)
		p := groth16.NewProof(curve)
		_, err = p.ReadFrom(bytes.NewReader(raw))
		check(err)
		a.Proof[i], err = rec.ValueOfProof[sw.G1Affine, sw.G2Affine](p)
		check(err)
	}
	if mode == "verify" {
		vk, err := loadGroth16Key("outer.vk")
		check(err)
		raw, err := os.ReadFile("outer.proof")
		check(err)
		start := time.Now()
		check(verifyGroth16WithKey(vk, &a, raw))
		fmt.Println("outer verification", time.Since(start), "bytes", len(raw))
		a.Auth[0], a.Auth[1] = a.Auth[1], a.Auth[0]
		if verifyGroth16WithKey(vk, &a, raw) == nil {
			t.Fatal("reordered inputs accepted")
		}
		return
	}
	fmt.Println("native five", native)
	start := time.Now()
	cs, err := frontend.Compile(curve.ScalarField(), r1cs.NewBuilder, &recursiveTree{Key: a.Key})
	check(err)
	mark := func(stage string) {
		rss, _ := processmetrics.PeakRSSKiB()
		fmt.Println(stage, time.Since(start), "peakKiB", rss)
		start = time.Now()
	}
	fmt.Println("constraints", cs.GetNbConstraints(), "public", cs.GetNbPublicVariables()-1)
	mark("compile")
	full, err := frontend.NewWitness(&a, curve.ScalarField())
	check(err)
	check(cs.IsSolved(full))
	mark("solve")
	if mode == "profile" {
		a.Proof[0], a.Proof[1] = a.Proof[1], a.Proof[0]
		invalid, err := frontend.NewWitness(&a, curve.ScalarField())
		check(err)
		if cs.IsSolved(invalid) == nil {
			t.Fatal("reordered private proofs accepted")
		}
		fmt.Println("rejected reordered private proofs")
		return
	}
	pk, vk, err := groth16.Setup(cs)
	check(err)
	mark("setup")
	if path := os.Getenv("TREE_CHECKPOINT"); path != "" {
		check(save(path, pk))
		mark("checkpoint")
	}
	check(save("outer.vk", vk))
	proof, err := groth16.Prove(cs, pk, full)
	check(err)
	mark("prove")
	check(save("outer.proof", proof))
}

// Compare decoded-plan, resident-key verification with the same framing checks.
func TestTreeVerificationCost(t *testing.T) {
	if os.Getenv("RECURSIVE_TREE") != "bench" {
		t.Skip("offline experiment")
	}
	check := func(err error) {
		if err != nil {
			t.Fatal(err)
		}
	}
	key, err := loadGroth16Key("inner.vk")
	check(err)
	outer, err := loadGroth16Key("outer.vk")
	check(err)
	raw, err := os.ReadFile("outer.proof")
	check(err)
	var a recursiveTree
	var plans [5]aggregationErrorCircuit
	var proofs [5][]byte
	size := 0
	for i := range a.Auth {
		name := fmt.Sprintf("2-v_proj-%d", i)
		_, plans[i], err = loadAggregationErrorPlan(name + ".plan")
		check(err)
		a.Auth[i] = plans[i].Authorization
		proofs[i], err = os.ReadFile(name + ".proof")
		check(err)
		size += len(proofs[i])
	}
	fmt.Println("payload", size, len(raw))
	verifyFive := func() {
		for i := range proofs {
			check(verifyGroth16WithKey(key, &plans[i], proofs[i]))
		}
	}
	verifyOne := func() { check(verifyGroth16WithKey(outer, &a, raw)) }
	elapsed := func(fn func()) int64 { start := time.Now(); fn(); return time.Since(start).Nanoseconds() }
	verifyFive()
	verifyOne()
	for i := 0; i < 50; i++ {
		var five, one int64
		if i%2 == 0 {
			five, one = elapsed(verifyFive), elapsed(verifyOne)
		} else {
			one, five = elapsed(verifyOne), elapsed(verifyFive)
		}
		fmt.Println("PAIR", i, five, one)
	}
	for i := range a.Auth {
		changed := a
		changed.Auth[i] = a.Auth[(i+1)%5]
		if verifyGroth16WithKey(outer, &changed, raw) == nil {
			t.Fatalf("substitution %d accepted", i)
		}
	}
	bad := bytes.Clone(raw)
	bad[20] ^= 1
	for _, b := range [][]byte{bad, raw[:len(raw)-1], append(bytes.Clone(raw), 0), proofs[0]} {
		if verifyGroth16WithKey(outer, &a, b) == nil {
			t.Fatal("invalid frame or proof accepted")
		}
	}
	fmt.Println("rejected 5 authorization changes and 4 proof mutations")
}
