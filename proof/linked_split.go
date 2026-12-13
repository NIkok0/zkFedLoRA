//go:build zkfed_split9 && zkfed_rank9 && zkfed_reuse_statement && zkfed_pack_bridge_trace && zkfed_bridge_sponge

package main

import (
	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	"github.com/consensys/gnark/frontend"

	"zkfedlora/proof/opening"
)

const linkedCommitmentCount = 18
const bridgeRows = 8
const linkedMagic = "ZTS9"
const linkedChallengeVersion = "split9-v1"

var linkedTensorNames = [...]string{"X", "G", "A", "B", "ATail", "BTail", "GradA", "GradB", "GradATail", "GradBTail", "DeltaY", "DeltaX", "DeltaYTail", "DeltaXTail"}

func linkedMatrixSystem() (*opening.MatrixProofSystem, error) {
	return opening.NewSplitNine(batch, bridgeWidth, true)
}

// Only the sums enter fixed-point rounding. Equal weights bind their
// homomorphic commitments, including both blinding terms, to the last
// two circuit tensors. All factor and gradient blocks use distinct powers.
func bindPartialSums(w []fr.Element) { w[12], w[13] = w[10], w[11] }

func (c *linkedCircuit) trace() [][]frontend.Variable {
	b := make([]frontend.Variable, bridgeWidth*rank)
	copy(b, c.Step.B[:])
	for i := len(c.Step.B); i < len(b); i++ {
		b[i] = 0
	}
	a0, b0, a1, b1 := opening.SplitNineFactors(c.Step.A[:], b)
	ga0, gb0, ga1, gb1 := opening.SplitNineFactors(c.RawGradA[:], c.RawGradB[:])
	return [][]frontend.Variable{padRows(c.Step.X[:], batch, inputWidth, frontend.Variable(0)), c.Step.G[:], a0, b0, a1, b1, ga0, gb0, ga1, gb1, c.DeltaY[:], c.DeltaX[:]}
}

func (c *linkedCircuit) setRaw(openings []opening.TensorOpening, indices [len(linkedTensorNames)]int) {
	v := func(i int) []fr.Element { return openings[indices[i]].Values }
	// A blocks are views. B blocks are strided and must be interleaved back.
	a, b, at, bt := opening.SplitNineFactors(c.RawGradA[:], c.RawGradB[:])
	for i := range a {
		a[i], b[i] = v(6)[i], v(7)[i]
	}
	for i := range at {
		at[i], bt[i] = v(8)[i], v(9)[i]
		copy(c.RawGradB[i*9:], b[i*8:i*8+8])
		c.RawGradB[i*9+8] = bt[i]
	}
	for i := range c.DeltaY {
		var y, x fr.Element
		y.Add(&v(10)[i], &v(12)[i])
		x.Add(&v(11)[i], &v(13)[i])
		c.DeltaY[i], c.DeltaX[i] = y, x
	}
}
