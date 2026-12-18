//go:build zkfed_packed_statement

package main

import (
	"fmt"
	"github.com/consensys/gnark-crypto/ecc"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
	"math/bits"
	"os"
	"testing"
)

func TestCore21019(t *testing.T) {
	if os.Getenv("CORE21019") != "1" {
		t.Skip("offline")
	}
	sizes := []int{4}
	if inputWidth == 64 && rank == 2 {
		sizes = append(sizes, 8, 16, 32, 64)
	}
	for _, clients := range sizes {
		c, err := aggregationErrorForMode("low-rank", clients, rank)
		if err != nil {
			t.Fatal(err)
		}
		cs, err := frontend.Compile(ecc.BLS12_377.ScalarField(), r1cs.NewBuilder, &c)
		if err != nil {
			t.Fatal(err)
		}
		n, p := cs.GetNbConstraints(), cs.GetNbPublicVariables()
		fmt.Println("core", clients, inputWidth, rank, n, p, 1<<bits.Len(uint(n+p-1)))
	}
}
