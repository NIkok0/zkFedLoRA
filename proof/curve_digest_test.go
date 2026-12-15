//go:build zkfed_width64 && zkfed_rank5 && zkfed_packed_statement

package main

import (
	"fmt"
	"math/big"
	"os"
	"slices"
	"testing"
	"time"

	fr "github.com/consensys/gnark-crypto/ecc/bw6-761/fr"
	native "github.com/consensys/gnark-crypto/ecc/bw6-761/fr/poseidon2"
	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
	sw "github.com/consensys/gnark/std/algebra/native/sw_bls12377"
	"github.com/consensys/gnark/std/hash/poseidon2"
	rec "github.com/consensys/gnark/std/recursion/groth16"
	"zkfedlora/proof/internal/processmetrics"
)

type digest294 struct {
	Root  frontend.Variable `gnark:",public"`
	Auth  []frontend.Variable
	Proof []rec.Proof[sw.G1Affine, sw.G2Affine]
	Key   rec.VerifyingKey[sw.G1Affine, sw.G2Affine, sw.GT] `gnark:"-"`
}

func domain294() *big.Int { return new(big.Int).SetBytes([]byte("zkFedLoRA/v1/27601/v_proj/64/5")) }

// Round, position (4 denotes root) and parent (255 denotes no parent).
// The low 253 bits hold a canonical inner scalar checked by chainTree.
func slot294(i int) *big.Int {
	parent := 4
	if i%5 == 4 {
		parent = 255
	}
	return new(big.Int).Lsh(big.NewInt(int64((2+i/5)<<16|(i%5)<<8|parent)), 253)
}

func root294(auth []frontend.Variable) fr.Element {
	h := native.NewHasher()
	var e fr.Element
	e.SetBigInt(domain294())
	h.WriteElements(e, fr.NewElement(uint64(len(auth))))
	for i, x := range auth {
		e.SetBigInt(new(big.Int).Add(slot294(i), x.(*big.Int)))
		h.WriteElements(e)
	}
	return h.SumDigest()
}

func (c *digest294) Define(api frontend.API) error {
	h, err := poseidon2.New(api)
	if err != nil {
		return err
	}
	h.Write(domain294(), len(c.Auth))
	for i, x := range c.Auth {
		h.Write(api.Add(slot294(i), x))
	}
	api.AssertIsEqual(h.Sum(), c.Root)
	tree := chainTree{Auth: c.Auth, Proof: c.Proof, Key: c.Key}
	return tree.Define(api)
}

func TestDigest294(t *testing.T) {
	if os.Getenv("DIGEST294") != "prove" {
		t.Skip("offline")
	}
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	a := public292(t)
	n := len(a.Auth)
	if n < 4 {
		t.Fatal("need at least four slots")
	}
	key := groth16.NewVerifyingKey(inner292)
	check(load("inner.vk", key))
	vk, err := rec.ValueOfVerifyingKeyFixed[sw.G1Affine, sw.G2Affine, sw.GT](key)
	check(err)
	for i := range a.Auth {
		data, err := os.ReadFile(fmt.Sprintf("inner%d.proof", i))
		check(err)
		p, err := read292(inner292, data)
		check(err)
		a.Proof[i], err = rec.ValueOfProof[sw.G1Affine, sw.G2Affine](p)
		check(err)
	}
	root := root294(a.Auth)
	valid := digest294{root, a.Auth, a.Proof, vk}
	field := outer292.ScalarField()
	start := time.Now()
	mark := func(stage string) {
		elapsed := time.Since(start)
		rss, _ := processmetrics.PeakRSSKiB()
		fmt.Println(stage, elapsed, "peakKiB", rss)
		start = time.Now()
	}
	cs, err := frontend.Compile(field, r1cs.NewBuilder, &digest294{Key: vk, Auth: make([]frontend.Variable, n), Proof: make([]rec.Proof[sw.G1Affine, sw.G2Affine], n)})
	check(err)
	if cs.GetNbPublicVariables() != 2 {
		t.Fatal("public arity")
	}
	fmt.Println("outer constraints", cs.GetNbConstraints(), "public", 1)
	mark("compile")
	full, err := frontend.NewWitness(&valid, field)
	check(err)
	check(cs.IsSolved(full))
	mark("solve")
	reject := func(name string, mutate func(*digest294)) {
		b := valid
		b.Auth = slices.Clone(valid.Auth)
		b.Proof = slices.Clone(valid.Proof)
		mutate(&b)
		w, err := frontend.NewWitness(&b, field)
		check(err)
		if cs.IsSolved(w) == nil {
			t.Fatal("accepted", name)
		}
		fmt.Println("rejected", name)
	}
	reject("swap-pairs", func(b *digest294) {
		b.Auth[0], b.Auth[1] = b.Auth[1], b.Auth[0]
		b.Proof[0], b.Proof[1] = b.Proof[1], b.Proof[0]
	})
	reject("duplicate-pair", func(b *digest294) { b.Auth[0] = b.Auth[1]; b.Proof[0] = b.Proof[1] })
	reject("omitted-tail", func(b *digest294) { b.Root = root294(b.Auth[:n-1]) })
	reject("wrong-proof", func(b *digest294) { b.Proof[0] = b.Proof[1] })
	if n > 5 {
		reject("cross-round-pair", func(b *digest294) { b.Auth[0] = b.Auth[5]; b.Proof[0] = b.Proof[5] })
	}
	reject("alias-with-rehashed-root", func(b *digest294) {
		b.Auth[0] = new(big.Int).Add(b.Auth[0].(*big.Int), inner292.ScalarField())
		b.Root = root294(b.Auth)
	})
	mark("controls")
	pk, out, err := groth16.Setup(cs)
	check(err)
	mark("setup")
	check(save("digest.vk", out))
	raw := root.Bytes()
	check(os.WriteFile("root.bin", raw[:], 0600))
	pub, err := full.Public()
	check(err)
	for i := 0; i < 3; i++ {
		start = time.Now()
		p, err := groth16.Prove(cs, pk, full)
		check(err)
		mark("prove")
		check(groth16.Verify(p, out, pub))
		if i == 0 {
			check(save("digest.proof", p))
		}
	}
}
