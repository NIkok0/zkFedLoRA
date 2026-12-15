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
	rec "github.com/consensys/gnark/std/recursion/groth16"
)

// Public order: authorization, packed metadata, then selected commitments.
// The role is fixed at compile time by the length of Links.
type compact296 struct {
	Node   aggregationErrorCircuit
	Meta   frontend.Variable   `gnark:",public"`
	Links  []frontend.Variable `gnark:",public"`
	Inputs [4]frontend.Variable
	Output frontend.Variable
}

func unpack296(api frontend.API, meta frontend.Variable) (radius, weight, base frontend.Variable) {
	bits := api.ToBinary(meta, 48)
	return api.FromBinary(bits[:28]...), api.FromBinary(bits[28:44]...), api.FromBinary(bits[44:]...)
}

func (c *compact296) Define(api frontend.API) error {
	r, w, b := unpack296(api, c.Meta)
	node := linkedNode295{Node: c.Node, Inputs: c.Inputs, Output: c.Output, Weight: w, Base: b, Radius: r}
	if err := node.Define(api); err != nil {
		return err
	}
	switch len(c.Links) {
	case 1:
		api.AssertIsEqual(c.Links[0], c.Output)
	case 4, 5:
		for j, x := range c.Inputs {
			api.AssertIsEqual(c.Links[j], x)
		}
		if len(c.Links) == 5 {
			api.AssertIsEqual(c.Links[4], c.Output)
		}
	default:
		return fmt.Errorf("unknown link shape")
	}
	return nil
}

func assignment296(t *testing.T, idx int, variant string, size int) compact296 {
	a := linkedAssignment295(t, idx, variant)
	r, w, b := a.Radius.(uint64), a.Weight.(uint64), a.Base.(uint64)
	if r >= 1<<28 || w >= 1<<16 || b >= 16 {
		t.Fatal("metadata overflow")
	}
	c := compact296{Node: a.Node, Meta: r | (w << 28) | (b << 44), Inputs: a.Inputs, Output: a.Output}
	if size != 1 {
		c.Links = append(c.Links, a.Inputs[:]...)
	}
	if size != 4 {
		c.Links = append(c.Links, a.Output)
	}
	return c
}

func TestInner296(t *testing.T) {
	mode := os.Getenv("COMPACT296")
	var sizes []int
	switch mode {
	case "packed":
		sizes = []int{5}
	case "split":
		sizes = []int{1, 4}
	default:
		t.Skip("offline")
	}
	field := inner292.ScalarField()
	for _, size := range sizes {
		c, err := aggregationErrorForMode("low-rank", 4, 5)
		must295(t, err)
		cs, err := frontend.Compile(field, r1cs.NewBuilder, &compact296{Node: c, Links: make([]frontend.Variable, size)})
		must295(t, err)
		fmt.Println("inner", size, "constraints", cs.GetNbConstraints(), "public", cs.GetNbPublicVariables()-1)
		if cs.GetNbPublicVariables() != size+3 {
			t.Fatal("arity")
		}
		start := time.Now()
		pk, vk, err := groth16.Setup(cs)
		must295(t, err)
		fmt.Println("setup", size, time.Since(start))
		must295(t, save(fmt.Sprintf("key%d.vk", size), vk))
		for i := 0; i < 13; i++ {
			idx, variant := i, "valid"
			if i >= 10 {
				idx = 4
				variant = []string{"disconnect", "weight", "budget"}[i-10]
			}
			if (size == 1 && idx%5 == 4) || (size == 4 && idx%5 != 4) {
				continue
			}
			a := assignment296(t, idx, variant, size)
			if i == 0 || i == 4 {
				for _, mask := range []uint64{1, 1 << 28, 1 << 44, 1 << 48} {
					bad := a
					bad.Meta = a.Meta.(uint64) ^ mask
					invalid, err := frontend.NewWitness(&bad, field)
					must295(t, err)
					if cs.IsSolved(invalid) == nil {
						t.Fatal("accepted metadata change", mask)
					}
				}
				bad := a
				bad.Links = append([]frontend.Variable(nil), a.Links...)
				bad.Links[0] = 0
				invalid, err := frontend.NewWitness(&bad, field)
				must295(t, err)
				if cs.IsSolved(invalid) == nil {
					t.Fatal("accepted changed commitment")
				}
				fmt.Println("rejected metadata and commitment changes", i)
			}
			full, err := frontend.NewWitness(&a, field)
			must295(t, err)
			pub, err := full.Public()
			must295(t, err)
			vec := pub.Vector().(bls.Vector)
			if vec[0] != a.Node.Authorization.(bls.Element) || vec[1] != bls.NewElement(a.Meta.(uint64)) {
				t.Fatal("public order")
			}
			start = time.Now()
			p, err := groth16.Prove(cs, pk, full, rec.GetNativeProverOptions(outer292.ScalarField(), field))
			must295(t, err)
			elapsed := time.Since(start)
			must295(t, groth16.Verify(p, vk, pub, rec.GetNativeVerifierOptions(outer292.ScalarField(), field)))
			fmt.Println("verified", i, variant, elapsed)
			must295(t, save(fmt.Sprintf("node%d.proof", i), p))
			must295(t, save(fmt.Sprintf("node%d.pub", i), &vec))
		}
	}
}

// Keep the P2.9.5 semantic checks identical across all three encodings.
// Unused private row entries are fixed to zero. The mode and both keys
// are constants in the outer circuit, never supplied by the prover.
func (c *tree295) publicInputs(api frontend.API, i int) ([]frontend.Variable, key295) {
	row := c.Rows[i]
	if c.Mode == "" {
		return row[:], c.Key
	}
	api.ToBinary(row[bound295], 28)
	api.ToBinary(row[weight295], 16)
	api.ToBinary(row[base295], 4)
	meta := api.Add(row[bound295], api.Mul(1<<28, row[weight295]), api.Mul(1<<44, row[base295]))
	v := []frontend.Variable{row[auth295], meta}
	if c.Mode == "packed" {
		return append(v, row[first295:output295+1]...), c.Key
	}
	if i%5 == 4 {
		api.AssertIsEqual(row[output295], 0)
		return append(v, row[first295:output295]...), c.RootKey
	}
	for _, x := range row[first295:output295] {
		api.AssertIsEqual(x, 0)
	}
	return append(v, row[output295]), c.Key
}

func (c *tree295) expand296(t *testing.T, i int, vec bls.Vector) {
	t.Helper()
	first, last := first295, output295+1
	if c.Mode == "split" {
		if i%5 == 4 {
			last = output295
		} else {
			first = output295
		}
	}
	if len(vec) != 2+last-first {
		t.Fatal("wrong node width")
	}
	row := &c.Rows[i]
	for j := range row {
		row[j] = 0
	}
	row[auth295] = vec[0].BigInt(new(big.Int))
	m := vec[1].BigInt(new(big.Int))
	if m.BitLen() > 48 {
		t.Fatal("noncanonical metadata")
	}
	meta := m.Uint64()
	row[bound295] = meta & ((1 << 28) - 1)
	row[weight295] = (meta >> 28) & 65535
	row[base295] = meta >> 44
	for j := first; j < last; j++ {
		row[j] = vec[j-first+2].BigInt(new(big.Int))
	}
}
