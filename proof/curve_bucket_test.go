//go:build zkfed_width64 && zkfed_rank5 && zkfed_packed_statement

package main

import (
	"fmt"
	"os"
	"slices"
	"testing"
	"time"

	bls "github.com/consensys/gnark-crypto/ecc/bls12-377/fr"
	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
	rec "github.com/consensys/gnark/std/recursion/groth16"
)

func bucket21011(policy string) int {
	total := 0
	for _, r := range policy {
		total += int(r - '0')
	}
	if total <= 16 {
		return 16
	}
	if total <= 24 {
		return 24
	}
	return 32
}

func pack21011(policy string, a stateNode210, capacity int) (budget2107, error) {
	n, e := compact2106(policy, a)
	b := budget2107{State: n.State}
	if e != nil {
		return b, e
	}
	if capacity == 11 {
		if len(n.Factors[0].A)+len(n.Factors[1].A)+len(n.Factors[2].A)+len(n.Factors[3].A) > 11*outputWidth {
			return b, fmt.Errorf("over capacity")
		}
	} else if bucket21011(policy) != capacity {
		return b, fmt.Errorf("wrong capacity")
	}
	b.Packed.A = make([]frontend.Variable, capacity*outputWidth)
	b.Packed.B = make([]frontend.Variable, capacity*inputWidth)
	for j := range b.Packed.A {
		b.Packed.A[j] = 0
	}
	for j := range b.Packed.B {
		b.Packed.B[j] = 0
	}
	offset := 0
	for _, f := range n.Factors {
		r := len(f.B) / inputWidth
		copy(b.Packed.A[offset*outputWidth:], f.A)
		for j := 0; j < inputWidth; j++ {
			copy(b.Packed.B[j*capacity+offset:], f.B[j*r:(j+1)*r])
		}
		offset += r
	}
	return b, nil
}

func TestBucket21011(t *testing.T) {
	if os.Getenv("VARIABLE21011") != "1" {
		t.Skip("offline")
	}
	field := inner292.ScalarField()
	incompatible := groth16.NewVerifyingKey(inner292)
	must295(t, load("key1.vk", incompatible))
	node, e := aggregationErrorForMode("low-rank", 4, rank)
	must295(t, e)
	padded := hetero2105{State: stateNode210{Core: compact296{Node: node, Links: make([]frontend.Variable, 1)}}}
	base, e := frontend.Compile(field, r1cs.NewBuilder, &padded)
	must295(t, e)
	begin := time.Now()
	bpk, bvk, e := groth16.Setup(base)
	must295(t, e)
	fmt.Println("reference", base.GetNbConstraints(), time.Since(begin).Nanoseconds())
	pair := 0
	for _, cap := range []int{16, 24} {
		name := map[int]string{16: "2222", 24: "2458"}[cap]
		must295(t, os.Chdir(name))
		shape, e := pack21011(name, stateAssignment210(t, 0), cap)
		must295(t, e)
		must295(t, os.Chdir(".."))
		cs, e := frontend.Compile(field, r1cs.NewBuilder, &shape)
		must295(t, e)
		fmt.Println("shape", cap, cs.GetNbConstraints(), cs.GetNbSecretVariables(), cs.GetNbPublicVariables()-1)
		start := time.Now()
		pk, vk, e := groth16.Setup(cs)
		must295(t, e)
		fmt.Println("setup", cap, time.Since(start).Nanoseconds())
		must295(t, save(fmt.Sprintf("cap%d.vk", cap), vk))
		for _, name := range cases2105 {
			must295(t, os.Chdir(name))
			for _, id := range []int{0, 1, 2, 3, 5, 6, 7, 8, 19, 20, 21, 22} {
				policy := policy2108(name, id)
				if bucket21011(policy) != cap {
					continue
				}
				original := stateAssignment210(t, id)
				if id == 0 || id == 5 || id == 19 {
					_, number, _ := stateCase210(id)
					radius := radius2106(t, number)
					for _, r := range []uint64{radius, radius - 1} {
						x := stateAssignment210(t, id)
						x.Core.Meta = x.Core.Meta.(uint64)&^uint64((1<<28)-1) | r
						x.Core.Node.Threshold = r * r
						x = retag2105(x, -1)
						w, e := frontend.NewWitness(&hetero2105{State: x}, field)
						must295(t, e)
						if (base.IsSolved(w) == nil) != (r == radius) {
							t.Fatal("reference boundary")
						}
						c, e := pack21011(policy, x, cap)
						must295(t, e)
						y, e := frontend.NewWitness(&c, field)
						must295(t, e)
						if (cs.IsSolved(y) == nil) != (r == radius) {
							t.Fatal("boundary", name, number, r)
						}
					}
					fmt.Println("boundary", name, number, radius)
				}
				a, e := pack21011(policy, original, cap)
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
				w, e := frontend.NewWitness(&hetero2105{State: original}, field)
				must295(t, e)
				reference := func() time.Duration {
					begin := time.Now()
					proof, e := groth16.Prove(base, bpk, w, rec.GetNativeProverOptions(outer292.ScalarField(), field))
					took := time.Since(begin)
					must295(t, e)
					must295(t, groth16.Verify(proof, bvk, pub, rec.GetNativeVerifierOptions(outer292.ScalarField(), field)))
					return took
				}
				var elapsedBase time.Duration
				if pair%2 == 0 {
					elapsedBase = reference()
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
				if pair%2 == 1 {
					elapsedBase = reference()
				}
				fmt.Println("paired", name, id, cap, elapsed.Nanoseconds(), elapsedBase.Nanoseconds(), pair%2)
				pair++
				must295(t, save(fmt.Sprintf("bucket%d.proof", id), p))
			}
			must295(t, os.Chdir(".."))
		}
	}

}

// Compare the routed coordinates with a separate direct indexing oracle.
// The two sentinel families have opposite signs and disjoint nonzero lanes.
type route21011 struct {
	Tag      frontend.Variable
	Packed   aggregationOutputFactors
	Expected [4]aggregationFactors
}

func (c *route21011) Define(api frontend.API) error {
	n := aggregationErrorCircuit{LowRank: true, Weights: []frontend.Variable{1, 1, 1, 1}, budget: &aggregationBudget{c.Packed, c.Tag}}
	if err := n.expandBudget(api); err != nil {
		return err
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

func fixture21011(code, cap int) (route21011, int) {
	var a route21011
	a.Tag = code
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
				f.B[j] = -1 - (j/rank)*cap - start - j%rank
			}
		}
		start += r
	}
	for i := 0; i < cap*outputWidth; i++ {
		v := 0
		if i/outputWidth < start {
			v = 1 + i
		}
		a.Packed.A = append(a.Packed.A, v)
	}
	for i := 0; i < cap*inputWidth; i++ {
		v := 0
		if i%cap < start {
			v = -1 - i
		}
		a.Packed.B = append(a.Packed.B, v)
	}
	return a, start
}

func TestRoute21011(t *testing.T) {
	if rank != 8 || os.Getenv("VARIABLE21011") != "1" {
		t.Skip("offline")
	}
	field := inner292.ScalarField()
	caps := []int{16, 24}
	if os.Getenv("OPEN21012") == "1" {
		caps = []int{11}
	}
	for _, cap := range caps {
		shape, _ := fixture21011(0, cap)
		cs, e := frontend.Compile(field, r1cs.NewBuilder, &shape)
		must295(t, e)
		check := func(c route21011, ok bool) {
			w, e := frontend.NewWitness(&c, field)
			must295(t, e)
			if (cs.IsSolved(w) == nil) != ok {
				t.Fatal("route", cap, c.Tag, ok)
			}
		}
		valid := 0
		for code := 0; code < 256; code++ {
			a, total := fixture21011(code, cap)
			ok := total <= cap && (cap != 24 || total > 16)
			check(a, ok)
			if ok {
				valid++
			}
		}
		code := 0
		if cap == 24 {
			code = 228
		}
		a, n := fixture21011(code, cap)
		a.Packed.A[n*outputWidth] = 1
		check(a, false)
		a.Packed.A[n*outputWidth] = 0
		a.Packed.B[n] = 1
		check(a, false)
		a.Packed.B[n] = 0
		a.Packed.A[0] = int64(1) << 40
		a.Expected[0].A[0] = int64(1) << 40
		check(a, false)
		fmt.Println("route", cap, valid, 256-valid, "rejected-tail-A-B-range")
	}
}
