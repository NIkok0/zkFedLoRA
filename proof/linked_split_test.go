//go:build zkfed_split9 && zkfed_rank9

package main

import (
	"testing"

	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	"github.com/consensys/gnark/frontend"

	"zkfedlora/proof/opening"
)

func TestSplitNineRawMatchesPadded(t *testing.T) {
	step := bridgeFixture()
	// Exercise nonzero ninth coordinates in both factors.
	for i := range step.A {
		step.A[i] = i%11 - 5
	}
	for i := range step.B {
		step.B[i] = i%13 - 6
	}
	input, err := matrixInputs(step)
	if err != nil {
		t.Fatal(err)
	}
	split, err := linkedMatrixSystem()
	if err != nil {
		t.Fatal(err)
	}
	idx, err := bridgeIndices(split.TensorNames())
	if err != nil {
		t.Fatal(err)
	}
	var ctx [32]byte
	statement, proof, openings, err := split.ProveWithOpenings(ctx, input)
	if err != nil || !split.Verify(statement, proof) {
		t.Fatalf("split proof: %v", err)
	}
	var c linkedCircuit
	c.setRaw(openings, idx)
	// Replacing only the tail commitment must invalidate the graph proof.
	statement.TensorCommitments[idx[4]] = statement.TensorCommitments[idx[5]]
	if split.Verify(statement, proof) {
		t.Fatal("accepted substituted tail")
	}
	padded, err := opening.NewMatrixProofSystem(opening.MatrixConfig{Tokens: batch, Width: bridgeWidth, Rank: 16, BatchOpenings: true})
	if err != nil {
		t.Fatal(err)
	}
	input.A = paddedFactor(input.A, false, fr.Element{})
	input.B = paddedFactor(input.B, true, fr.Element{})
	_, _, ref, err := padded.ProveWithOpenings(ctx, input)
	if err != nil {
		t.Fatal(err)
	}
	for k, values := range [][]frontend.Variable{c.DeltaY[:], c.RawGradA[:], c.RawGradB[:], c.DeltaX[:]} {
		for j, v := range values {
			if v != ref[k+6].Values[openingIndex(j, k == 2)] {
				t.Fatalf("different raw tensor %d at %d", k, j)
			}
		}
	}
}
