package main

import (
	"fmt"

	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/std/hash/poseidon2"
)

const sketchDomain = 0x4c4f57385631 + (inputWidth-64)*256 // LOW8V1, width 64, Q24 directions and Q48 tail

// Reuse a salt only within one approved calibration version. A verifier
// must obtain the expected commitment independently of the prover.
type committedActivation struct {
	Dense        bool `gnark:"-"`
	Separate     bool `gnark:"-"`
	BatchFactors bool `gnark:"-"`
	Base         aggregationErrorCircuit
	Digest       frontend.Variable `gnark:",public"`
	X            [8 * inputWidth]frontend.Variable
	Tail         frontend.Variable
	Salt         frontend.Variable
}

func (c *committedActivation) Define(api frontend.API) error {
	api.AssertIsDifferent(c.Salt, 0)
	h, err := poseidon2.New(api)
	if err != nil {
		return err
	}
	h.Write(sketchDomain, c.Salt, c.Tail)
	// Eight biased 29-bit digits fit in one field element. All digit
	// ranges and the tail are constrained by the same activation relation.
	for i := 0; i < len(c.X); i += 8 {
		var limb frontend.Variable = 0
		for _, x := range c.X[i : i+8] {
			limb = api.Add(api.Mul(limb, 1<<29), api.Add(x, 1<<28))
		}
		h.Write(limb)
	}
	api.AssertIsEqual(h.Sum(), c.Digest)
	c.Base.LowRank = !c.Dense
	a := activationCircuit{Base: c.Base, X: c.X, Tail: c.Tail, BatchMetric: true, BatchFactors: c.BatchFactors, SeparateGram: c.Separate}
	return a.Define(api)
}

func sketchCommitment(x []int64, tail int64, salt fr.Element) (fr.Element, error) {
	if len(x) != 8*inputWidth || tail < 0 || tail >= 1<<49 || salt.IsZero() {
		return fr.Element{}, fmt.Errorf("invalid metric opening")
	}
	fields := []fr.Element{fr.NewElement(sketchDomain), salt, fr.NewElement(uint64(tail))}
	radix := fr.NewElement(1 << 29)
	for i := 0; i < len(x); i += 8 {
		var limb fr.Element
		for _, v := range x[i : i+8] {
			if v < -(1<<28) || v >= 1<<28 {
				return fr.Element{}, fmt.Errorf("invalid direction")
			}
			digit := fr.NewElement(uint64(v + 1<<28))
			limb.Mul(&limb, &radix).Add(&limb, &digit)
		}
		fields = append(fields, limb)
	}
	return decoderHash(fields...), nil
}
