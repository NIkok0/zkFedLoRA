//go:build zkfed_width64 && zkfed_rank5 && zkfed_packed_statement

package main

import (
	"fmt"
	"math/big"
	"os"
	"slices"
	"testing"
	"time"

	bls "github.com/consensys/gnark-crypto/ecc/bls12-377/fr"
	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/backend/witness"
	"github.com/consensys/gnark/constraint"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
	rec "github.com/consensys/gnark/std/recursion/groth16"
)

type native2106 struct {
	State   stateNode210
	Factors [4]aggregationOutputFactors
}

// The compact witness has no inactive lanes. Constants fill only the
// commitment encoding so both modes attest to identical public values.
func (c *native2106) Define(api frontend.API) error {
	s := c.State
	if err := c.bind2106(api, &s); err != nil {
		return err
	}
	return s.Define(api)
}

func (c *native2106) bind2106(api frontend.API, s *stateNode210) error {
	node := &s.Core.Node
	if rank != 8 || len(node.Clients) != 0 || len(s.Core.Links) != 1 {
		return fmt.Errorf("bad group shape")
	}
	node.Clients = make([]aggregationFactors, 4)
	bits := api.ToBinary(s.Original[0], 128)
	for i, x := range c.Factors {
		r := len(x.A) / outputWidth
		code := slices.Index([]int{2, 4, 5, 8}, r)
		if code < 0 || len(x.A) != r*outputWidth || len(x.B) != r*inputWidth {
			return fmt.Errorf("bad rank")
		}
		api.AssertIsEqual(bits[2*i], code&1)
		api.AssertIsEqual(bits[2*i+1], code>>1)
		node.activeRanks = append(node.activeRanks, r)
		dst := &node.Clients[i]
		for j := range dst.A {
			dst.A[j] = 0
		}
		for j := range dst.B {
			dst.B[j] = 0
		}
		copy(dst.A[:], x.A)
		for j := 0; j < inputWidth; j++ {
			copy(dst.B[j*rank:j*rank+r], x.B[j*r:(j+1)*r])
		}
	}
	return nil
}

func compact2106(name string, a stateNode210) (native2106, error) {
	c := native2106{State: a}
	c.State.Core.Node.Clients = nil
	if rank != 8 || len(name) != 4 {
		return c, fmt.Errorf("policy")
	}
	for i, ch := range name {
		r := int(ch - '0')
		if !slices.Contains([]int{2, 4, 5, 8}, r) {
			return c, fmt.Errorf("rank")
		}
		x := a.Core.Node.Clients[i]
		f := &c.Factors[i]
		f.A = append(f.A, x.A[:r*outputWidth]...)
		for _, v := range x.A[r*outputWidth:] {
			if v != nil && v != int64(0) {
				return c, fmt.Errorf("nonzero A tail")
			}
		}
		for j := 0; j < inputWidth; j++ {
			row := x.B[j*rank : (j+1)*rank]
			f.B = append(f.B, row[:r]...)
			for _, v := range row[r:] {
				if v != nil && v != int64(0) {
					return c, fmt.Errorf("nonzero B tail")
				}
			}
		}
	}
	return c, nil
}

// All three layouts must bind the original public vector. Keep witness
// construction and both verification checks outside the proving timer.
func pairedWitness(t *testing.T, id int, assignment frontend.Circuit) (witness.Witness, witness.Witness) {
	t.Helper()
	full, err := frontend.NewWitness(assignment, inner292.ScalarField())
	must295(t, err)
	pub, err := full.Public()
	must295(t, err)
	var ref bls.Vector
	must295(t, load(fmt.Sprintf("node%d.pub", id), &ref))
	if !slices.Equal(ref, pub.Vector().(bls.Vector)) {
		t.Fatal("public mismatch", id)
	}
	return full, pub
}

func provePaired(t *testing.T, cs constraint.ConstraintSystem, pk groth16.ProvingKey, vk, incompatible groth16.VerifyingKey, full, pub witness.Witness) (groth16.Proof, time.Duration) {
	t.Helper()
	field := inner292.ScalarField()
	start := time.Now()
	p, err := groth16.Prove(cs, pk, full, rec.GetNativeProverOptions(outer292.ScalarField(), field))
	elapsed := time.Since(start)
	must295(t, err)
	verify := func(key groth16.VerifyingKey) error {
		return groth16.Verify(p, key, pub, rec.GetNativeVerifierOptions(outer292.ScalarField(), field))
	}
	must295(t, verify(vk))
	if verify(incompatible) == nil {
		t.Fatal("incompatible key accepted")
	}
	return p, elapsed
}

func TestNative2106(t *testing.T) {
	name := os.Getenv("NATIVE2106")
	if name == "" {
		t.Skip("offline")
	}
	field := inner292.ScalarField()
	example := stateAssignment210(t, 0)
	shape, e := compact2106(name, example)
	must295(t, e)
	cs, e := frontend.Compile(field, r1cs.NewBuilder, &shape)
	must295(t, e)
	k := rank
	for _, x := range shape.Factors {
		k += len(x.A) / outputWidth
	}
	fmt.Println("shape", name, k, cs.GetNbConstraints(), cs.GetNbSecretVariables(), cs.GetNbPublicVariables()-1)
	bad, e := compact2106(name, retag2105(stateAssignment210(t, 0), retagSlot2107(name)))
	must295(t, e)
	w, e := frontend.NewWitness(&bad, field)
	must295(t, e)
	if cs.IsSolved(w) == nil {
		t.Fatal("retag accepted")
	}
	fmt.Println("rejected retag")
	start := time.Now()
	pk, vk, e := groth16.Setup(cs)
	must295(t, e)
	fmt.Println("setup", time.Since(start).Nanoseconds())
	must295(t, save("native.vk", vk))
	padded := groth16.NewVerifyingKey(inner292)
	must295(t, load("../key1.vk", padded))
	for _, id := range []int{0, 1, 2, 3, 5, 6, 7, 8, 19, 20, 21, 22} {
		a, e := compact2106(name, stateAssignment210(t, id))
		must295(t, e)
		full, pub := pairedWitness(t, id, &a)
		p, elapsed := provePaired(t, cs, pk, vk, padded, full, pub)
		fmt.Println("paired", id, elapsed.Nanoseconds())
		must295(t, save(fmt.Sprintf("native%d.proof", id), p))
	}
}

// Independent dense integer oracle for the first group in each round.
// The fixture guard bounds each signed product below 2^50.
func radius2106(t *testing.T, number int) uint64 {
	var w aggregationErrorWitness
	must295(t, readRoundJSON(fmt.Sprintf("%d-v_proj-0.private", number), 1<<20, &w))
	sum := new(big.Int)
	for i := 0; i < inputWidth; i++ {
		for j := 0; j < outputWidth; j++ {
			dot := func(x roundAdapter) int64 {
				var s int64
				for k := 0; k < rank; k++ {
					b, a := x.B[i*rank+k], x.A[k*outputWidth+j]
					if a <= -1<<25 || a >= 1<<25 || b <= -1<<25 || b >= 1<<25 {
						t.Fatal("fixture range")
					}
					s += a * b
				}
				return s
			}
			v := -4 * dot(w.Candidate)
			for _, x := range w.Clients {
				v += dot(x)
			}
			z := big.NewInt(v)
			sum.Add(sum, z.Mul(z, z))
		}
	}
	if sum.Sign() == 0 {
		t.Fatal("zero residual")
	}
	sum.Sub(sum, big.NewInt(1))
	return sum.Sqrt(sum).Uint64() + 1
}
func TestBoundary2106(t *testing.T) {
	if os.Getenv("BOUND2106") != "1" {
		t.Skip("offline")
	}
	field := inner292.ScalarField()
	node, e := aggregationErrorForMode("low-rank", 4, rank)
	must295(t, e)
	shape := hetero2105{State: stateNode210{Core: compact296{Node: node, Links: make([]frontend.Variable, 1)}}}
	base, e := frontend.Compile(field, r1cs.NewBuilder, &shape)
	must295(t, e)
	for _, name := range cases2105 {
		must295(t, os.Chdir(name))
		compact, e := compact2106(name, stateAssignment210(t, 0))
		must295(t, e)
		cs, e := frontend.Compile(field, r1cs.NewBuilder, &compact)
		must295(t, e)
		for n, id := range []int{0, 5, 19} {
			radius := radius2106(t, n+2)
			for _, r := range []uint64{radius, radius - 1} {
				a := stateAssignment210(t, id)
				a.Core.Meta = a.Core.Meta.(uint64)&^uint64((1<<28)-1) | r
				a.Core.Node.Threshold = r * r
				a = retag2105(a, -1)
				b := hetero2105{State: a}
				c, e := compact2106(name, a)
				must295(t, e)
				x, e := frontend.NewWitness(&b, field)
				must295(t, e)
				y, e := frontend.NewWitness(&c, field)
				must295(t, e)
				if (base.IsSolved(x) == nil) != (r == radius) || (cs.IsSolved(y) == nil) != (r == radius) {
					t.Fatal("boundary", name, n, r)
				}
			}
			fmt.Println("boundary", name, n+2, radius)
		}
		must295(t, os.Chdir(".."))
	}
}
