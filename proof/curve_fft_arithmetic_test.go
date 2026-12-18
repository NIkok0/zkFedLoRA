//go:build zkfed_width64 && zkfed_rank5 && zkfed_packed_statement

package main

import (
	"math/big"
	"testing"
	"zkfedlora/proof/internal/recursion"

	native "github.com/consensys/gnark-crypto/ecc/bls12-377"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
	sw "github.com/consensys/gnark/std/algebra/native/sw_bls12377"
)

type check297 struct {
	Meta  frontend.Variable
	Point sw.G1Affine
	Key   key295 `gnark:"-"`
}

func (c *check297) Define(api frontend.API) error {
	key, _, err := recursion.FoldMetadata(api, c.Key, []frontend.Variable{0, c.Meta})
	if err != nil {
		return err
	}
	api.AssertIsEqual(c.Point.X, key.G1.K[0].X)
	api.AssertIsEqual(c.Point.Y, key.G1.K[0].Y)
	return nil
}

func TestFold297(t *testing.T) {
	_, _, g, _ := native.Generators()
	var offset native.G1Affine
	offset.Neg(&g) // digit 1 makes the accumulator pass through infinity.
	var shape check297
	shape.Key.G1.K = []sw.G1Affine{sw.NewG1Affine(offset), sw.NewG1Affine(g), sw.NewG1Affine(g)}
	field := outer292.ScalarField()
	cs, err := frontend.Compile(field, r1cs.NewBuilder, &shape)
	must295(t, err)
	check := func(m uint64, delta int64, valid bool) {
		var point native.G1Affine
		point.ScalarMultiplication(&g, new(big.Int).Add(new(big.Int).SetUint64(m), big.NewInt(delta)))
		point.Add(&point, &offset)
		w, e := frontend.NewWitness(&check297{Meta: m, Point: sw.NewG1Affine(point)}, field)
		must295(t, e)
		if (cs.IsSolved(w) == nil) != valid {
			t.Fatalf("metadata %x, delta %d", m, delta)
		}
	}
	for _, m := range []uint64{0, 1, 2, 3, 4, 1 << 28, 1 << 44, 0xaaaaaaaaaaaa, 0x555555555555, (1 << 48) - 1} {
		check(m, 0, true)
		check(m, 1, false)
	}
	for i := 0; i < 48; i++ {
		check(1<<i, 0, true)
	}
	check(1<<48, 0, false)
	check(1<<48|1, 0, false)
}
