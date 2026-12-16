//go:build zkfed_width64 && zkfed_rank5 && zkfed_packed_statement

package main

import (
	"fmt"
	"math/bits"
	"os"
	"testing"

	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
	sw "github.com/consensys/gnark/std/algebra/native/sw_bls12377"
	rec "github.com/consensys/gnark/std/recursion/groth16"
)

// Only compile shapes and set up the matching inner keys. No training
// assignment or timing from a rank-5 fixture is reused for another rank.
func TestRankProbe2103(t *testing.T) {
	if os.Getenv("PROBE2103") != "1" {
		t.Skip("offline")
	}
	fixed := func(size int) key295 {
		node, err := aggregationErrorForMode("low-rank", 4, rank)
		must295(t, err)
		shape := stateNode210{Core: compact296{Node: node, Links: make([]frontend.Variable, size)}}
		cs, err := frontend.Compile(inner292.ScalarField(), r1cs.NewBuilder, &shape)
		must295(t, err)
		if cs.GetNbPublicVariables() != size+5 {
			t.Fatal("inner arity")
		}
		fmt.Println("inner", rank, size, cs.GetNbConstraints(), cs.GetNbPublicVariables()-1)
		_, key, err := groth16.Setup(cs)
		must295(t, err)
		vk, err := rec.ValueOfVerifyingKeyFixed[sw.G1Affine, sw.G2Affine, sw.GT](key)
		must295(t, err)
		return vk
	}
	shape := window2101{Key: fixed(1), RootKey: fixed(5)}
	for _, n := range []int{1, 3, 6} {
		shape.Frames = make([]frame2101, n)
		cs, err := frontend.Compile(outer292.ScalarField(), r1cs.NewBuilder, &shape)
		must295(t, err)
		if cs.GetNbPublicVariables() != 7 {
			t.Fatal("outer arity")
		}
		fmt.Println("outer", rank, n, cs.GetNbConstraints(), 1<<bits.Len(uint(cs.GetNbConstraints()+6)))
	}
}
