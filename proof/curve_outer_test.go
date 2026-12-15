//go:build zkfed_width64 && zkfed_rank5 && zkfed_packed_statement

package main

import (
	"bytes"
	"fmt"
	"math/big"
	"os"
	"slices"
	"strconv"
	"testing"
	"time"

	"github.com/consensys/gnark-crypto/ecc"
	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
	sw "github.com/consensys/gnark/std/algebra/native/sw_bls12377"
	"github.com/consensys/gnark/std/math/emulated"
	rec "github.com/consensys/gnark/std/recursion/groth16"
	"zkfedlora/proof/internal/processmetrics"
)

type chainTree struct {
	Auth  []frontend.Variable `gnark:",public"`
	Proof []rec.Proof[sw.G1Affine, sw.G2Affine]
	Key   rec.VerifyingKey[sw.G1Affine, sw.G2Affine, sw.GT] `gnark:"-"`
}

func (c *chainTree) Define(api frontend.API) error {
	v, err := rec.NewVerifier[sw.ScalarField, sw.G1Affine, sw.G2Affine, sw.GT](api)
	if err != nil {
		return err
	}
	f, err := emulated.NewField[sw.ScalarField](api)
	if err != nil {
		return err
	}
	for i := range c.Proof {
		x := f.FromBits(api.ToBinary(c.Auth[i], inner292.ScalarField().BitLen())...)
		f.AssertIsInRange(x)
		w := rec.Witness[sw.ScalarField]{Public: []emulated.Element[sw.ScalarField]{*x}}
		if err = v.AssertProof(c.Key, c.Proof[i], w, rec.WithSubgroupCheck()); err != nil {
			return err
		}
	}
	return nil
}

func read292(id ecc.ID, raw []byte) (groth16.Proof, error) {
	p := groth16.NewProof(id)
	r := bytes.NewReader(raw)
	if _, err := p.ReadFrom(r); err != nil {
		return nil, err
	}
	if r.Len() != 0 {
		return nil, fmt.Errorf("trailing bytes")
	}
	var b bytes.Buffer
	if _, err := p.WriteTo(&b); err != nil {
		return nil, err
	}
	if !bytes.Equal(raw, b.Bytes()) {
		return nil, fmt.Errorf("noncanonical proof")
	}
	return p, nil
}

func public292(t *testing.T) chainTree {
	n := 5
	if v := os.Getenv("SCALE293"); v != "" {
		size, err := strconv.Atoi(v)
		if err != nil || !slices.Contains([]int{1, 2, 3, 4, 8, 10, 16, 32}, size) {
			t.Fatal("invalid scale")
		}
		n = size
	}
	a := chainTree{Auth: make([]frontend.Variable, n), Proof: make([]rec.Proof[sw.G1Affine, sw.G2Affine], n)}
	var auth []string
	if err := readRoundJSON("auth.json", 4096, &auth); err != nil || len(auth) != n {
		t.Fatal("invalid authorizations", err)
	}
	for i, s := range auth {
		x, ok := new(big.Int).SetString(s, 10)
		if !ok || x.Sign() < 0 || x.Cmp(inner292.ScalarField()) >= 0 || x.String() != s {
			t.Fatal("invalid scalar")
		}
		a.Auth[i] = x
	}
	return a
}

func TestOuter292(t *testing.T) {
	if os.Getenv("CHAIN292") != "outer" {
		t.Skip("offline")
	}
	check := func(e error) {
		if e != nil {
			t.Fatal(e)
		}
	}
	a := public292(t)
	vk := groth16.NewVerifyingKey(inner292)
	check(load("inner.vk", vk))
	var err error
	a.Key, err = rec.ValueOfVerifyingKeyFixed[sw.G1Affine, sw.G2Affine, sw.GT](vk)
	check(err)
	for i := range a.Auth {
		raw, err := os.ReadFile(fmt.Sprintf("inner%d.proof", i))
		check(err)
		p, err := read292(inner292, raw)
		check(err)
		a.Proof[i], err = rec.ValueOfProof[sw.G1Affine, sw.G2Affine](p)
		check(err)
	}
	field := outer292.ScalarField()
	start := time.Now()
	mark := func(stage string) {
		elapsed := time.Since(start)
		rss, _ := processmetrics.PeakRSSKiB()
		fmt.Println(stage, elapsed, "peakKiB", rss)
		start = time.Now()
	}
	cs, err := frontend.Compile(field, r1cs.NewBuilder, &chainTree{Key: a.Key, Auth: make([]frontend.Variable, len(a.Auth)), Proof: make([]rec.Proof[sw.G1Affine, sw.G2Affine], len(a.Auth))})
	check(err)
	fmt.Println("outer constraints", cs.GetNbConstraints(), "public", cs.GetNbPublicVariables()-1)
	mark("compile")
	full, err := frontend.NewWitness(&a, field)
	check(err)
	check(cs.IsSolved(full))
	mark("solve")
	bad := a
	bad.Proof = slices.Clone(a.Proof)
	bad.Auth = slices.Clone(a.Auth)
	if len(a.Auth) > 1 {
		bad.Proof[1], bad.Proof[0] = bad.Proof[0], bad.Proof[1]
	} else {
		bad.Auth[0] = 0
	}
	invalid, err := frontend.NewWitness(&bad, field)
	check(err)
	if cs.IsSolved(invalid) == nil {
		t.Fatal("wrong statement/proof pairing accepted")
	}
	bad = a
	bad.Auth = slices.Clone(a.Auth)
	bad.Auth[0] = new(big.Int).Add(a.Auth[0].(*big.Int), inner292.ScalarField())
	invalid, err = frontend.NewWitness(&bad, field)
	check(err)
	if cs.IsSolved(invalid) == nil {
		t.Fatal("scalar alias accepted")
	}
	mark("rejected mismatch and scalar alias")
	pk, key, err := groth16.Setup(cs)
	check(err)
	mark("setup")
	check(save("outer.vk", key))
	reps := 1
	if os.Getenv("SCALE293") != "" {
		reps = 3
	}
	pub, err := full.Public()
	check(err)
	for i := 0; i < reps; i++ {
		start = time.Now()
		proof, err := groth16.Prove(cs, pk, full)
		check(err)
		mark("prove")
		check(groth16.Verify(proof, key, pub))
		if i == 0 {
			check(save("outer.proof", proof))
		}
	}
}

func TestVerify292(t *testing.T) {
	mode := os.Getenv("CHAIN292")
	if mode != "bench" && mode != "verify" {
		t.Skip("offline")
	}
	check := func(e error) {
		if e != nil {
			t.Fatal(e)
		}
	}
	a := public292(t)
	vk := groth16.NewVerifyingKey(outer292)
	check(load("outer.vk", vk))
	raw, err := os.ReadFile("outer.proof")
	check(err)
	outer := func(b *chainTree, data []byte) error {
		w, e := frontend.NewWitness(b, outer292.ScalarField(), frontend.PublicOnly())
		if e != nil {
			return e
		}
		p, e := read292(outer292, data)
		if e != nil {
			return e
		}
		return groth16.Verify(p, vk, w)
	}
	check(outer(&a, raw))
	for i := range a.Auth {
		changed := a
		changed.Auth = slices.Clone(a.Auth)
		if len(a.Auth) > 1 {
			changed.Auth[i] = a.Auth[(i+1)%len(a.Auth)]
		} else {
			changed.Auth[i] = 0
		}
		if outer(&changed, raw) == nil {
			t.Fatal("accepted substituted input", i)
		}
	}
	if len(raw) == 0 {
		t.Fatal("empty proof")
	}
	bad := bytes.Clone(raw)
	bad[len(raw)/2] ^= 1
	for _, data := range [][]byte{bad, raw[:len(raw)-1], append(bytes.Clone(raw), 0)} {
		if outer(&a, data) == nil {
			t.Fatal("accepted changed proof")
		}
	}
	fmt.Println("verified outer, rejected", len(a.Auth), "input changes and three proof changes")
	if mode == "verify" {
		return
	}
	key := groth16.NewVerifyingKey(inner292)
	check(load("inner.vk", key))
	proofs := make([][]byte, len(a.Auth))
	plans := make([]aggregationErrorCircuit, len(a.Auth))
	size := 0
	for i := range proofs {
		proofs[i], err = os.ReadFile(fmt.Sprintf("inner%d.proof", i))
		check(err)
		size += len(proofs[i])
		plans[i], err = aggregationErrorForMode("low-rank", 4, 5)
		check(err)
		plans[i].Authorization = a.Auth[i]
	}
	fmt.Println("payload", size, len(raw))
	direct := func() {
		for i := range proofs {
			w, e := frontend.NewWitness(&plans[i], inner292.ScalarField(), frontend.PublicOnly())
			check(e)
			p, e := read292(inner292, proofs[i])
			check(e)
			check(groth16.Verify(p, key, w, rec.GetNativeVerifierOptions(outer292.ScalarField(), inner292.ScalarField())))
		}
	}
	one := func() { check(outer(&a, raw)) }
	elapsed := func(fn func()) int64 { start := time.Now(); fn(); return time.Since(start).Nanoseconds() }
	direct()
	one()
	for i := range 50 {
		var x, y int64
		if i%2 == 0 {
			x, y = elapsed(direct), elapsed(one)
		} else {
			y, x = elapsed(one), elapsed(direct)
		}
		fmt.Println("PAIR", i, x, y)
	}
}
