//go:build zkfed_width64 && zkfed_rank5 && zkfed_packed_statement

package main

import (
	"fmt"
	"math/big"

	"os"
	"slices"
	"strings"
	"testing"
	"time"

	bls "github.com/consensys/gnark-crypto/ecc/bls12-377/fr"
	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
	rec "github.com/consensys/gnark/std/recursion/groth16"
)

type budget2107 struct {
	State  stateNode210
	Packed aggregationOutputFactors
}

func (c *budget2107) Define(api frontend.API) error {
	s := c.State
	if len(s.Core.Links) != 1 {
		return fmt.Errorf("group required")
	}
	s.Core.Node.budget = &aggregationBudget{c.Packed, s.Original[0]}
	return s.Define(api)
}
func pack2107(name string, a stateNode210) (budget2107, error) {
	n, e := compact2106(name, a)
	b := budget2107{State: n.State}
	if e != nil {
		return b, e
	}
	for _, f := range n.Factors {
		b.Packed.A = append(b.Packed.A, f.A...)
	}
	for i := 0; i < inputWidth; i++ {
		for _, f := range n.Factors {
			r := len(f.B) / inputWidth
			b.Packed.B = append(b.Packed.B, f.B[i*r:(i+1)*r]...)
		}
	}
	if len(b.Packed.A) != groupBudget*outputWidth {
		return b, fmt.Errorf("budget mismatch")
	}
	return b, nil
}
func policy2108(schedule string, id int) string {
	if os.Getenv("ADAPTIVE2109") == "1" {
		raw, err := os.ReadFile("schedule.txt")
		if err != nil {
			panic(err)
		}
		rows := strings.Fields(string(raw))
		idx, round, _ := stateCase210(id)
		if len(rows) != 12 || idx%5 == 4 {
			panic("invalid adaptive schedule")
		}
		p := rows[4*(round-2)+idx%5]
		if len(p) != 4 {
			panic("invalid rank tuple")
		}
		return p
	}
	if len(schedule) == 4 {
		return schedule
	}
	_, round, _ := stateCase210(id)
	offset := 4 * (round - 2)
	return schedule[offset : offset+4]
}

func TestBudget2107(t *testing.T) {
	if os.Getenv("BUDGET2107") != "1" {
		t.Skip("offline")
	}
	field := inner292.ScalarField()
	must295(t, os.Chdir(cases2105[0]))
	shape, e := pack2107(policy2108(cases2105[0], 0), stateAssignment210(t, 0))
	must295(t, e)
	must295(t, os.Chdir(".."))
	cs, e := frontend.Compile(field, r1cs.NewBuilder, &shape)
	must295(t, e)
	fmt.Println("shape", cs.GetNbConstraints(), cs.GetNbSecretVariables(), cs.GetNbPublicVariables()-1)
	start := time.Now()
	pk, vk, e := groth16.Setup(cs)
	must295(t, e)
	fmt.Println("setup", time.Since(start).Nanoseconds())
	must295(t, save("budget.vk", vk))
	for _, name := range cases2105 {
		must295(t, os.Chdir(name))
		bad, e := pack2107(policy2108(name, 0), retag2105(stateAssignment210(t, 0), retagSlot2107(name)))
		must295(t, e)
		w, e := frontend.NewWitness(&bad, field)
		must295(t, e)
		if cs.IsSolved(w) == nil {
			t.Fatal("retag accepted")
		}
		// Rotate the tag while preserving the total. Rehash the state and
		// authorization, keeping the committed inputs and packed lanes fixed.
		changed := stateAssignment210(t, 0)
		limb := changed.Original[0].(bls.Element)
		value := limb.BigInt(new(big.Int))
		low := byte(value.Uint64())
		value.Xor(value, big.NewInt(int64(low^(low<<2|low>>6))))
		limb.SetBigInt(value)
		changed.Original[0] = limb
		rotated, e := pack2107(policy2108(name, 0), retag2105(changed, -1))
		must295(t, e)
		w, e = frontend.NewWitness(&rotated, field)
		must295(t, e)
		if cs.IsSolved(w) == nil {
			t.Fatal("same-total relabel accepted")
		}
		fmt.Println("rejected", name, "wrong-total", "same-total")
		for n, id := range []int{0, 5, 19} {
			radius := radius2106(t, n+2)
			for _, r := range []uint64{radius, radius - 1} {
				a := stateAssignment210(t, id)
				a.Core.Meta = a.Core.Meta.(uint64)&^uint64((1<<28)-1) | r
				a.Core.Node.Threshold = r * r
				a = retag2105(a, -1)

				c, e := pack2107(policy2108(name, id), a)
				must295(t, e)
				y, e := frontend.NewWitness(&c, field)
				must295(t, e)
				if (cs.IsSolved(y) == nil) != (r == radius) {
					t.Fatal("boundary", name, n, r)
				}
			}
			fmt.Println("boundary", name, n+2, radius)
		}
		keyPath := "native.vk"
		if os.Getenv("DYNAMIC2108") == "1" {
			keyPath = "../key1.vk"
		}
		incompatible := groth16.NewVerifyingKey(inner292)
		must295(t, load(keyPath, incompatible))
		for _, id := range []int{0, 1, 2, 3, 5, 6, 7, 8, 19, 20, 21, 22} {
			policy := policy2108(name, id)
			original := stateAssignment210(t, id)
			if len(name) == 12 || os.Getenv("ADAPTIVE2109") == "1" {
				limb := original.Original[0].(bls.Element)
				code := limb.BigInt(new(big.Int)).Uint64() & 255
				for j, ch := range policy {
					if []rune("2458")[(code>>(2*j))&3] != ch {
						t.Fatal("wrong allocation", name, id)
					}
				}
				fmt.Println("tag", name, id, code)
			}
			a, e := pack2107(policy, original)
			must295(t, e)
			full, e := frontend.NewWitness(&a, field)
			must295(t, e)
			pub, e := full.Public()
			must295(t, e)
			var ref bls.Vector
			must295(t, load(fmt.Sprintf("node%d.pub", id), &ref))
			if !slices.Equal(ref, pub.Vector().(bls.Vector)) {
				t.Fatal("public mismatch")
			}
			start = time.Now()
			p, e := groth16.Prove(cs, pk, full, rec.GetNativeProverOptions(outer292.ScalarField(), field))
			must295(t, e)
			elapsed := time.Since(start)
			verify := func(v groth16.VerifyingKey) error {
				return groth16.Verify(p, v, pub, rec.GetNativeVerifierOptions(outer292.ScalarField(), field))
			}
			must295(t, verify(vk))
			if verify(incompatible) == nil {
				t.Fatal("incompatible key accepted")
			}
			fmt.Println("paired", name, id, elapsed.Nanoseconds())
			must295(t, save(fmt.Sprintf("budget%d.proof", id), p))
		}
		must295(t, os.Chdir(".."))
	}
}

// Exhaust the entire byte, comparing every expanded coordinate to a
// separate host-side concatenation oracle with distinct A and B sentinels.
type routing2107 struct {
	Tag      frontend.Variable
	Expected [4]aggregationFactors
}

func sentinel2107() aggregationOutputFactors {
	var f aggregationOutputFactors
	for i := 0; i < groupBudget*outputWidth; i++ {
		f.A = append(f.A, i+1)
	}
	for i := 0; i < groupBudget*inputWidth; i++ {
		f.B = append(f.B, -1-i)
	}
	return f
}
func (c *routing2107) Define(api frontend.API) error {
	n := aggregationErrorCircuit{LowRank: true, Weights: []frontend.Variable{1, 1, 1, 1}, budget: &aggregationBudget{sentinel2107(), c.Tag}}
	if e := n.expandBudget(api); e != nil {
		return e
	}
	for i, x := range n.Clients {
		for j, v := range x.A {
			api.AssertIsEqual(v, c.Expected[i].A[j])
		}
		for j, v := range x.B {
			api.AssertIsEqual(v, c.Expected[i].B[j])
		}
	}
	return nil
}
func TestRouting2107(t *testing.T) {
	if rank != 8 {
		t.Skip("rank eight")
	}
	field := inner292.ScalarField()
	cs, e := frontend.Compile(field, r1cs.NewBuilder, &routing2107{})
	must295(t, e)
	valid := 0
	for code := 0; code < 256; code++ {
		a := routing2107{Tag: code}
		start := 0
		for i := range a.Expected {
			r := []int{2, 4, 5, 8}[(code>>(2*i))&3]
			f := &a.Expected[i]
			for j := range f.A {
				f.A[j] = 0
				if j/outputWidth < r {
					f.A[j] = 1 + start*outputWidth + j
				}
			}
			for j := range f.B {
				f.B[j] = 0
				if j%rank < r {
					f.B[j] = -1 - (j/rank)*groupBudget - start - j%rank
				}
			}
			start += r
		}
		w, e := frontend.NewWitness(&a, field)
		must295(t, e)
		if (cs.IsSolved(w) == nil) != (start == 19) {
			t.Fatal("code", code)
		}
		if start == 19 {
			valid++
		}
	}
	if valid != 28 {
		t.Fatal(valid)
	}
	fmt.Println("routing", valid, 256-valid)
}
