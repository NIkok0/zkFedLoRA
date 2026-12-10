//go:build zkfed_reuse_statement && zkfed_pack_bridge_trace

package main

import (
	"math/big"
	"testing"

	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
)

func TestPackedBridgeTraceBoundaries(t *testing.T) {
	bias := fr.NewElement(bridgeTraceBias)
	minimum := *new(fr.Element).Neg(&bias)
	one := fr.One()
	maximumWord := new(big.Int).Sub(bridgeTraceRadix, big.NewInt(1))
	maximum := *new(fr.Element).SetBigInt(maximumWord)
	maximum.Sub(&maximum, &bias)
	next := *new(fr.Element).Add(&minimum, &one)
	packed, err := nativePackedTrace([]fr.Element{minimum, next, maximum, {}})
	if err != nil {
		t.Fatal(err)
	}
	expected := new(big.Int).Add(bridgeTraceRadix, maximumWord)
	if len(packed) != 2 || packed[0].BigInt(new(big.Int)).Cmp(expected) != 0 || !packed[1].Equal(&bias) {
		t.Fatalf("unexpected packed boundary values: %v", packed)
	}
	for _, invalid := range []fr.Element{*new(fr.Element).Sub(&minimum, &one), *new(fr.Element).Add(&maximum, &one)} {
		if _, err := nativePackedTrace([]fr.Element{invalid}); err == nil {
			t.Fatal("accepted a trace value outside the rescale interval")
		}
	}
}
