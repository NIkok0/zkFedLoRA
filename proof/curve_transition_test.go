//go:build zkfed_width64 && zkfed_rank5 && zkfed_packed_statement

package main

import (
	"fmt"
	"math/big"
	"os"
	"testing"
	"time"

	bls "github.com/consensys/gnark-crypto/ecc/bls12-377/fr"
	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
	sw "github.com/consensys/gnark/std/algebra/native/sw_bls12377"
	rec "github.com/consensys/gnark/std/recursion/groth16"
	"zkfedlora/proof/internal/processmetrics"
)

type transition210 struct {
	Tree      tree295
	Starts    [10]frontend.Variable
	Rounds    [10]frontend.Variable
	Ends      [2]frontend.Variable
	LocalOnly bool `gnark:"-"`
}

func (a *transition210) Define(api frontend.API) error {
	err := a.Tree.defineTree(api, func(i int) []frontend.Variable {
		extra := []frontend.Variable{a.Starts[i], a.Rounds[i]}
		if i%5 == 4 {
			extra = append([]frontend.Variable{a.Ends[i/5]}, extra...)
		}
		return extra
	})
	if err != nil || a.LocalOnly {
		return err
	}
	total := frontend.Variable(0)
	for i, row := range a.Tree.Rows {
		api.AssertIsEqual(a.Rounds[i], 2+i/5)
		if i%5 != 4 {
			api.AssertIsEqual(a.Starts[i], a.Starts[i/5*5+4])
		}
		total = api.Add(total, row[bound295])
	}
	api.AssertIsEqual(a.Ends[0], a.Starts[9])
	// All radii are 28-bit integers. This bounds the sum of certificates,
	// not the propagation of model error through subsequent training.
	api.ToBinary(api.Sub(radius295, total), 28)
	return nil
}

func (a *transition210) put(t *testing.T, slot, id int) {
	t.Helper()
	var v bls.Vector
	must295(t, load(fmt.Sprintf("node%d.pub", id), &v))
	root := slot%5 == 4
	if (root && len(v) != 9) || (!root && len(v) != 5) {
		t.Fatal("role mismatch")
	}
	a.Starts[slot] = v[len(v)-2].BigInt(new(big.Int))
	a.Rounds[slot] = v[len(v)-1].BigInt(new(big.Int))
	v = v[:len(v)-2]
	if root {
		a.Ends[slot/5] = v[6].BigInt(new(big.Int))
		v = v[:6]
	}
	a.Tree.expand296(t, slot, v)
	data, err := os.ReadFile(fmt.Sprintf("node%d.proof", id))
	must295(t, err)
	p, err := read292(inner292, data)
	must295(t, err)
	a.Tree.Proofs[slot], err = rec.ValueOfProof[sw.G1Affine, sw.G2Affine](p)
	must295(t, err)
}

func TestTransition210(t *testing.T) {
	if os.Getenv("STATE210") != "outer" {
		t.Skip("offline")
	}
	fixed := func(path string) key295 {
		k := groth16.NewVerifyingKey(inner292)
		must295(t, load(path, k))
		vk, err := rec.ValueOfVerifyingKeyFixed[sw.G1Affine, sw.G2Affine, sw.GT](k)
		must295(t, err)
		return vk
	}
	shape := transition210{Tree: tree295{Key: fixed("key1.vk"), RootKey: fixed("key5.vk"), Mode: "split", Fold: true}}
	a := shape
	expected := make([]frontend.Variable, 10)
	for i := range expected {
		a.put(t, i, i)
		z := stateAssignment210(t, i).Core.Node.Authorization.(bls.Element)
		expected[i] = z.BigInt(new(big.Int))
	}
	anchor := root294(expected)
	a.Tree.rehash()
	if a.Tree.Root != anchor {
		t.Fatal("wrong root")
	}
	raw := anchor.Bytes()
	must295(t, os.WriteFile("root.bin", raw[:], 0600))
	field := outer292.ScalarField()
	for _, local := range []bool{true, false} {
		shape.LocalOnly = local
		start := time.Now()
		mark := func(label string) {
			elapsed := time.Since(start)
			rss, _ := processmetrics.PeakRSSKiB()
			fmt.Println(label, elapsed, "peakKiB", rss)
			start = time.Now()
		}
		cs, err := frontend.Compile(field, r1cs.NewBuilder, &shape)
		must295(t, err)
		fmt.Println("local", local, "constraints", cs.GetNbConstraints(), "public", cs.GetNbPublicVariables()-1)
		if cs.GetNbPublicVariables() != 2 {
			t.Fatal("public count")
		}
		mark("compile")
		full, err := frontend.NewWitness(&a, field)
		must295(t, err)
		must295(t, cs.IsSolved(full))
		mark("solve")
		for _, tc := range []struct {
			name    string
			offset  int
			ids     []int
			localOK bool
		}{
			{"rollback", 5, []int{13, 14, 15, 16, 17}, true},
			{"mixed-start", 5, []int{13}, true},
			{"replay", 5, []int{0, 1, 2, 3, 4}, true},
			{"reverse", 0, []int{5, 6, 7, 8, 9, 0, 1, 2, 3, 4}, true},
			{"window-budget", 4, []int{18}, true},
			{"disconnect", 4, []int{10}, false},
			{"wrong-weight", 4, []int{11}, false},
			{"round-budget", 4, []int{12}, false},
			{"duplicate", 0, []int{1}, false},
			{"cross-group", 0, []int{5}, false},
		} {
			b := a
			for j, id := range tc.ids {
				b.put(t, tc.offset+j, id)
			}
			b.Tree.rehash()
			if b.Tree.Root == a.Tree.Root {
				t.Fatal("unchanged", tc.name)
			}
			w, e := frontend.NewWitness(&b, field)
			must295(t, e)
			e = cs.IsSolved(w)
			if (e == nil) != (local && tc.localOK) {
				t.Fatal("control", tc.name, e)
			}
			fmt.Println("case", tc.name, "accepted", e == nil)
		}
		mark("controls")
		if local {
			continue
		}
		pk, vk, err := groth16.Setup(cs)
		must295(t, err)
		mark("setup")
		must295(t, save("digest.vk", vk))
		pub, err := full.Public()
		must295(t, err)
		for i := 0; i < 3; i++ {
			start = time.Now()
			p, e := groth16.Prove(cs, pk, full)
			must295(t, e)
			mark("prove")
			must295(t, groth16.Verify(p, vk, pub))
			if i == 0 {
				must295(t, save("digest.proof", p))
			}
		}
	}
}
