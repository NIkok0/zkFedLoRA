//go:build zkfed_packed_statement

package main

import (
	"encoding/binary"
	"testing"

	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
)

type packedTensorTestCircuit struct {
	Values [8]frontend.Variable
	Limbs  [2]frontend.Variable `gnark:",public"`
}

func (c *packedTensorTestCircuit) Define(api frontend.API) error {
	fields := circuitStatementTensor(api, tensor{c.Values[:], 2, 4})
	for i, limb := range c.Limbs {
		api.AssertIsEqual(fields[i+2], limb)
	}
	return nil
}

func TestPackedStatementSignedBoundaries(t *testing.T) {
	const minSigned = -(1 << 31)
	const maxSigned = (1 << 31) - 1
	values := []int64{minSigned, maxSigned, -1, 0, 42, -42, minSigned + 1, maxSigned - 1}
	var leading []byte
	for _, value := range values[:7] {
		leading = binary.BigEndian.AppendUint32(leading, uint32(value-minSigned))
	}
	var expected fr.Element
	expected.SetBytes(leading)
	native := nativeStatementTensor(values, 2, 4)
	if len(native) != 4 || !native[2].Equal(&expected) || native[3].Uint64() != uint64(values[7]-minSigned) {
		t.Fatal("packed fields disagree with independent big-endian encoding")
	}

	cs, err := frontend.Compile(curve.ScalarField(), r1cs.NewBuilder, &packedTensorTestCircuit{})
	if err != nil {
		t.Fatal(err)
	}
	solve := func() error {
		limbs := nativeStatementTensor(values, 2, 4)
		assignment := packedTensorTestCircuit{Limbs: [2]frontend.Variable{limbs[2], limbs[3]}}
		for i, value := range values {
			assignment.Values[i] = value
		}
		witness, err := frontend.NewWitness(&assignment, curve.ScalarField())
		if err != nil {
			t.Fatal(err)
		}
		_, err = cs.Solve(witness)
		return err
	}
	if err := solve(); err != nil {
		t.Fatal(err)
	}
	values[7] = maxSigned + 1
	if err := solve(); err == nil {
		t.Fatal("accepted an out-of-range digit with matching packed arithmetic")
	}
}
