//go:build !zkfed_split9

package main

import (
	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	"github.com/consensys/gnark/frontend"

	"zkfedlora/proof/opening"
)

const linkedCommitmentCount = 10
const bridgeRows = openingRows

func bindPartialSums([]fr.Element) {}

// The eight tensors are ordered as X, G, A, B, DeltaY, GradA, GradB, DeltaX.
var linkedTensorNames = [...]string{"X", "G", "A", "B", "DeltaY", "GradA", "GradB", "DeltaX"}

func linkedMatrixSystem() (*opening.MatrixProofSystem, error) {
	return opening.NewMatrixProofSystem(opening.MatrixConfig{
		Tokens: batch, Width: bridgeWidth, Rank: openingRows, BatchOpenings: true,
	})
}

func (c *linkedCircuit) trace() [][]frontend.Variable {
	b := make([]frontend.Variable, bridgeWidth*rank)
	copy(b, c.Step.B[:])
	for i := len(c.Step.B); i < len(b); i++ {
		b[i] = 0
	}
	return [][]frontend.Variable{
		padRows(c.Step.X[:], batch, inputWidth, frontend.Variable(0)),
		c.Step.G[:], paddedFactor(c.Step.A[:], false, frontend.Variable(0)), paddedFactor(b, true, frontend.Variable(0)),
		c.DeltaY[:], paddedFactor(c.RawGradA[:], false, frontend.Variable(0)), paddedFactor(c.RawGradB[:], true, frontend.Variable(0)), c.DeltaX[:],
	}
}

func (c *linkedCircuit) setRaw(openings []opening.TensorOpening, indices [len(linkedTensorNames)]int) {
	raw := [4][]frontend.Variable{c.DeltaY[:], c.RawGradA[:], c.RawGradB[:], c.DeltaX[:]}
	for i, entries := range raw {
		for j := range entries {
			entries[j] = openings[indices[i+4]].Values[openingIndex(j, i == 2)]
		}
	}
}
