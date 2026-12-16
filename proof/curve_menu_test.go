//go:build zkfed_width64 && zkfed_rank5 && zkfed_packed_statement

package main

import (
	"math/big"
	"testing"

	native "github.com/consensys/gnark-crypto/ecc/bls12-377"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
	sw "github.com/consensys/gnark/std/algebra/native/sw_bls12377"
)

// All group proofs use the same selected key. Build this table once in
// the circuit from that key, never from independent witness points.
type table2106 [24][3]sw.G1Affine

func multiples2106(api frontend.API, p sw.G1Affine) (out table2106) {
	for i := range out {
		twice := p
		twice.AddUnified(api, p)
		triple := twice
		triple.AddUnified(api, p)
		out[i] = [3]sw.G1Affine{p, twice, triple}
		if i+1 < len(out) {
			p = twice
			p.AddUnified(api, twice)
		}
	}
	return
}
func (table *table2106) add(api frontend.API, offset sw.G1Affine, m frontend.Variable) sw.G1Affine {
	bits := api.ToBinary(m, 48)
	for j, row := range table {
		var term sw.G1Affine
		term.Lookup2(api, bits[2*j], bits[2*j+1], sw.G1Affine{X: 0, Y: 0}, row[0], row[1], row[2])
		offset.AddUnified(api, term)
	}
	return offset
}

type check2106 struct {
	Base, Offset, Point sw.G1Affine
	Meta                frontend.Variable
}

func (c *check2106) Define(api frontend.API) error {
	table := multiples2106(api, c.Base)
	point := table.add(api, c.Offset, c.Meta)
	api.AssertIsEqual(point.X, c.Point.X)
	api.AssertIsEqual(point.Y, c.Point.Y)
	return nil
}
func TestMenuArithmetic2106(t *testing.T) {
	_, _, g, _ := native.Generators()
	field := outer292.ScalarField()
	cs, e := frontend.Compile(field, r1cs.NewBuilder, &check2106{})
	must295(t, e)
	for _, scale := range []int64{1, 7, 103} {
		var base, offset native.G1Affine
		base.ScalarMultiplication(&g, big.NewInt(scale))
		offset.Neg(&base)
		for _, m := range []uint64{0, 1, 2, 3, 4, 17, 1 << 28, 1 << 44, 1<<48 - 1, 1 << 48} {
			for _, delta := range []uint64{0, 1} {
				var p native.G1Affine
				p.ScalarMultiplication(&base, new(big.Int).SetUint64(m+delta))
				p.Add(&p, &offset)
				a := check2106{Base: sw.NewG1Affine(base), Offset: sw.NewG1Affine(offset), Meta: m, Point: sw.NewG1Affine(p)}
				w, e := frontend.NewWitness(&a, field)
				must295(t, e)
				if (cs.IsSolved(w) == nil) != (m < 1<<48 && delta == 0) {
					t.Fatal(scale, m, delta)
				}
			}
		}
	}
}
