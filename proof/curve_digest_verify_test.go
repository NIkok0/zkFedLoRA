//go:build zkfed_width64 && zkfed_rank5 && zkfed_packed_statement

package main

import (
	"bytes"
	"fmt"
	"math/big"
	"os"
	"testing"
	"time"

	bls "github.com/consensys/gnark-crypto/ecc/bls12-377/fr"
	fr "github.com/consensys/gnark-crypto/ecc/bw6-761/fr"
	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/frontend"
)

// Reconstruct authorizations independently of the prover's submitted root.
// Run in a private replay directory rebuilt from the archived panel.
func TestAnchor294(t *testing.T) {
	if os.Getenv("DIGEST294") != "anchor" {
		t.Skip("offline")
	}
	a := public292(t)
	var mids [4]bls.Element
	edges := 0
	for i, x := range a.Auth {
		c := assignment377(t, i)
		auth := c.Authorization.(bls.Element)
		if auth.BigInt(new(big.Int)).Cmp(x.(*big.Int)) != 0 {
			t.Fatal("untrusted authorization", i)
		}
		var w aggregationErrorWitness
		if err := readRoundJSON(fmt.Sprintf("%d-v_proj-%d.private", 2+i/5, i%5), 1<<20, &w); err != nil {
			t.Fatal(err)
		}
		if i%5 < 4 {
			mids[i%5] = hashAdapter377(w.Candidate)
			continue
		}
		for j, v := range w.Clients {
			if hashAdapter377(v) != mids[j] {
				t.Fatal("disconnected group", i, j)
			}
			edges++
		}
	}
	fmt.Println("matched nodes", len(a.Auth), "edges", edges)
	for _, n := range []int{4, 8, 16, 32} {
		root := root294(a.Auth[:n])
		raw := root.Bytes()
		if err := os.WriteFile(fmt.Sprintf("expected-%d.bin", n), raw[:], 0600); err != nil {
			t.Fatal(err)
		}
	}
}

func TestVerify294(t *testing.T) {
	mode := os.Getenv("DIGEST294")
	if mode != "verify" && mode != "bench" {
		t.Skip("offline")
	}
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	read := func(path string) []byte { data, err := os.ReadFile(path); check(err); return data }
	key := func(path string) groth16.VerifyingKey {
		v := groth16.NewVerifyingKey(outer292)
		check(load(path, v))
		return v
	}
	verify := func(c frontend.Circuit, raw []byte, k groth16.VerifyingKey) error {
		w, err := frontend.NewWitness(c, outer292.ScalarField(), frontend.PublicOnly())
		if err != nil {
			return err
		}
		p, err := read292(outer292, raw)
		if err != nil {
			return err
		}
		return groth16.Verify(p, k, w)
	}
	var root fr.Element
	check(root.SetBytesCanonical(read("root.bin")))
	vk := key("digest.vk")
	raw := read("digest.proof")
	witness := digest294{Root: root}
	one := func() { check(verify(&witness, raw, vk)) }
	one()
	var other fr.Element
	other.Add(&root, new(fr.Element).SetOne())
	if verify(&digest294{Root: other}, raw, vk) == nil {
		t.Fatal("changed root")
	}
	changed := bytes.Clone(raw)
	changed[len(changed)/2] ^= 1
	for _, b := range [][]byte{changed, raw[:len(raw)-1], append(bytes.Clone(raw), 0)} {
		if verify(&witness, b, vk) == nil {
			t.Fatal("malformed proof")
		}
	}
	fmt.Println("verified root and rejected root change and three frame changes")
	if mode == "verify" {
		return
	}
	a := public292(t)
	if root294(a.Auth) != root {
		t.Fatal("root does not match baseline")
	}
	original := read("outer.proof")
	old := key("outer.vk")
	many := func() { check(verify(&a, original, old)) }
	many()
	one()
	elapsed := func(f func()) int64 { start := time.Now(); f(); return time.Since(start).Nanoseconds() }
	for i := 0; i < 50; i++ {
		var x, y int64
		if i%2 == 0 {
			x, y = elapsed(many), elapsed(one)
		} else {
			y, x = elapsed(one), elapsed(many)
		}
		fmt.Println("PAIR", i, x, y)
	}
}
