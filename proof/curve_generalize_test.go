//go:build zkfed_width64 && zkfed_rank5 && zkfed_packed_statement

package main

import (
	"fmt"
	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
	sw "github.com/consensys/gnark/std/algebra/native/sw_bls12377"
	"github.com/consensys/gnark/std/commitments/pedersen"
	rec "github.com/consensys/gnark/std/recursion/groth16"
	"math/bits"
	"os"
	"strconv"
	"testing"
)

// Compile the actual four-group window without fabricating a longer trajectory.
func TestSpan21019(t *testing.T) {
	raw := os.Getenv("FRAMES21019")
	if raw == "" {
		t.Skip("offline")
	}
	fixed := func(path string) key295 {
		k := groth16.NewVerifyingKey(inner292)
		must295(t, load(path, k))
		v, e := rec.ValueOfVerifyingKeyFixed[sw.G1Affine, sw.G2Affine, sw.GT](k)
		must295(t, e)
		return v
	}
	a := window2101{Key: fixed("budget.vk"), BitKey: fixed("key1.vk"), RootKey: fixed("key5.vk"), Frames: make([]frame2101, len(raw)), Hybrid: true, ShareMSM: os.Getenv("MSM21017") == "1"}
	for r, ch := range raw {
		if ch < '0' || ch > '4' {
			t.Fatal("bad count")
		}
		n := int(ch - '0')
		a.PerFrame = append(a.PerFrame, n)
		for j := 0; j < n; j++ {
			a.Frames[r].Proofs[j].Commitments = make([]pedersen.Commitment[sw.G1Affine], 1)
		}
	}
	cs, e := frontend.Compile(outer292.ScalarField(), r1cs.NewBuilder, &a)
	must295(t, e)
	n, p := cs.GetNbConstraints(), cs.GetNbPublicVariables()
	fmt.Println("span", raw, a.ShareMSM, n, p, 1<<bits.Len(uint(n+p-1)))
}

// Pair adjacent masks on the same five real trajectories, alternating order.
func TestBoundary21019(t *testing.T) {
	if os.Getenv("BOUNDARY21019") != "1" {
		t.Skip("offline")
	}
	if len(cases2105) != 5 || os.Getenv("SEEDS21019") != "1" {
		t.Fatal("seed panel")
	}
	var arms [2]func(int, int)
	for j := range arms {
		fmt.Println("arm", j+8)
		t.Setenv("MASK21014", strconv.Itoa(j+8))
		runWindow2101(t, strconv.Itoa(j+8)+"/public", func(f func(int, int)) { arms[j] = f })
	}
	for rep := 0; rep < 3; rep++ {
		for j := range cases2105 {
			i := (j + rep) % len(cases2105)
			for k := 0; k < 2; k++ {
				arm := (5*rep + j + k) % 2
				fmt.Println("arm", arm+8)
				arms[arm](i, rep)
			}
		}
	}
}
