//go:build zkfed_reuse_statement && zkfed_pack_bridge_trace && zkfed_bridge_sponge

package main

import (
	"testing"

	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
)

type testBridgeSpongeCircuit struct {
	Fields []frontend.Variable
	Digest frontend.Variable `gnark:",public"`
}

func (c *testBridgeSpongeCircuit) Define(api frontend.API) error {
	hasher, err := newBridgeCircuitHasher(api)
	if err != nil {
		return err
	}
	hasher.Write(c.Fields...)
	api.AssertIsEqual(hasher.Sum(), c.Digest)
	return nil
}

func TestBridgeSpongePaddingAndDomains(t *testing.T) {
	for size := 1; size <= 2*bridgeSpongeRate+1; size++ {
		message := []fr.Element{fr.NewElement(traceDomain)}
		message = append(message, make([]fr.Element, size-1)...)
		digest := nativeBridgeDigest(message)
		padded := nativeBridgeDigest(append(message, fr.Element{}))
		if digest.Equal(&padded) {
			t.Fatalf("trailing zero was ignored for size %d", size)
		}
		c := testBridgeSpongeCircuit{Fields: make([]frontend.Variable, size)}
		cs, err := frontend.Compile(curve.ScalarField(), r1cs.NewBuilder, &c)
		if err != nil {
			t.Fatal(err)
		}
		for i, value := range message {
			c.Fields[i] = value
		}
		solve := func(digest fr.Element) error {
			t.Helper()
			c.Digest = digest
			w, err := frontend.NewWitness(&c, curve.ScalarField())
			if err != nil {
				t.Fatal(err)
			}
			_, err = cs.Solve(w)
			return err
		}
		if err := solve(digest); err != nil {
			t.Fatalf("native and circuit sponge disagree for size %d: %v", size, err)
		}
		message[0] = fr.NewElement(maskDomain)
		if err := solve(nativeBridgeDigest(message)); err == nil {
			t.Fatalf("accepted a digest from a different domain for size %d", size)
		}
	}
}
