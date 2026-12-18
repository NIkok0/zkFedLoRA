//go:build zkfed_width64 && zkfed_rank5 && zkfed_packed_statement

package main

import (
	"fmt"
	"os"
	"testing"
	"zkfedlora/proof/internal/recursion"

	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
	sw "github.com/consensys/gnark/std/algebra/native/sw_bls12377"
	"github.com/consensys/gnark/std/math/emulated"
	rec "github.com/consensys/gnark/std/recursion/groth16"
)

// Isolate recursive leaf verification. The public triples are auth, metadata,
// output. This benchmark does not implement root aggregation or group routing.
type fanout21019 struct {
	Share  bool                   `gnark:"-"`
	Key    key295                 `gnark:"-"`
	State  [2]frontend.Variable   `gnark:",public"`
	Rows   [][3]frontend.Variable `gnark:",public"`
	Local  [][2]frontend.Variable
	Proofs []rec.Proof[sw.G1Affine, sw.G2Affine]
}

func (c *fanout21019) Define(api frontend.API) error {
	v, err := rec.NewVerifier[sw.ScalarField, sw.G1Affine, sw.G2Affine, sw.GT](api)
	if err != nil {
		return err
	}
	f, err := emulated.NewField[sw.ScalarField](api)
	if err != nil {
		return err
	}
	scalar := func(x frontend.Variable) *emulated.Element[sw.ScalarField] {
		s := f.FromBits(api.ToBinary(x, inner292.ScalarField().BitLen())...)
		f.AssertIsInRange(s)
		return s
	}
	var term *sw.G1Affine
	if c.Share {
		curve, e := sw.NewCurve(api)
		if e != nil {
			return e
		}
		k := c.Key.G1.K
		if len(k) != 6 || len(c.Key.CommitmentKeys) != 0 {
			return fmt.Errorf("expected bit key")
		}
		term, e = curve.MultiScalarMul([]*sw.G1Affine{&k[4], &k[5]}, []*sw.Scalar{scalar(c.State[0]), scalar(c.State[1])})
		if e != nil {
			return e
		}
	}
	for i, row := range c.Rows {
		for j := range c.State {
			api.AssertIsEqual(c.Local[i][j], c.State[j])
		}
		key, inputs, e := recursion.FoldMetadata(api, c.Key, append(row[:], c.Local[i][:]...))
		if e != nil {
			return e
		}
		if c.Share {
			offset := key.G1.K[0]
			offset.AddUnified(api, *term)
			key.G1.K = []sw.G1Affine{offset, key.G1.K[1], key.G1.K[2]}
			inputs = inputs[:2]
		}
		w := rec.Witness[sw.ScalarField]{}
		for _, x := range inputs {
			w.Public = append(w.Public, *scalar(x))
		}
		if e = v.AssertProof(key, c.Proofs[i], w, rec.WithSubgroupCheck()); e != nil {
			return e
		}
	}
	return nil
}

func TestFanout21019(t *testing.T) {
	if os.Getenv("FANOUT21019") != "1" {
		t.Skip("offline")
	}
	k := groth16.NewVerifyingKey(inner292)
	must295(t, load("key1.vk", k))
	vk, e := rec.ValueOfVerifyingKeyFixed[sw.G1Affine, sw.G2Affine, sw.GT](k)
	must295(t, e)
	for _, n := range []int{2, 4, 8, 16} {
		for _, share := range []bool{false, true} {
			a := fanout21019{Key: vk, Share: share, Rows: make([][3]frontend.Variable, n), Local: make([][2]frontend.Variable, n), Proofs: make([]rec.Proof[sw.G1Affine, sw.G2Affine], n)}
			cs, e := frontend.Compile(outer292.ScalarField(), r1cs.NewBuilder, &a)
			must295(t, e)
			fmt.Println("fanout", n, share, cs.GetNbConstraints(), cs.GetNbPublicVariables())
		}
	}
}
