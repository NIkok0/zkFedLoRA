//go:build zkfed_layout && zkfed_reuse_statement && zkfed_pack_bridge_trace && zkfed_bridge_sponge

package main

import (
	"strconv"

	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	"github.com/consensys/gnark/frontend"

	"zkfedlora/proof/opening"
)

// Refuse overlays compiled against another token count or width.
var _ [layoutTokens]struct{} = [batch]struct{}{}
var _ [64]struct{} = [bridgeWidth]struct{}{}

const linkedMagic = "ZTA1"
const padMatrixInputs = false
const linkedCommitmentCount = 2 + 8*len(blocks)
const deltaStart = 2 + 4*len(blocks)

func linkedMatrixSystem() (*opening.MatrixProofSystem, error) {
	return opening.NewJointLayout(opening.RankLayout{Tokens: batch, Width: bridgeWidth, Rank: rank, Blocks: blocks[:]})
}

var linkedTensorNames = func() (names [2 + 6*len(blocks)]string) {
	names[0], names[1] = "X", "G"
	for i := range blocks {
		suffix := ""
		if i > 0 {
			suffix = "_" + strconv.Itoa(i)
		}
		for j, key := range []string{"A", "B", "GradA", "GradB"} {
			names[2+4*i+j] = key + suffix
		}
		names[deltaStart+2*i], names[deltaStart+2*i+1] = "DeltaY"+suffix, "DeltaX"+suffix
	}
	return
}()

// Sum partial deltas before rounding. Every factor and gradient block
// retains a separate challenge power, including padded coordinates.
func bindPartialSums(w []fr.Element) {
	for i := deltaStart + 2; i < len(w); i++ {
		w[i] = w[i-2]
	}
}

func (c *linkedCircuit) trace() [][]frontend.Variable {
	out := [][]frontend.Variable{padRows(c.Step.X[:], batch, inputWidth, frontend.Variable(0)), c.Step.G[:]}
	offset := 0
	for _, b := range blocks {
		for k, src := range [][]frontend.Variable{c.Step.A[:], c.Step.B[:], c.RawGradA[:], c.RawGradB[:]} {
			part := make([]frontend.Variable, b*bridgeWidth)
			for j := range part {
				coord, index := offset+j/bridgeWidth, offset*bridgeWidth+j
				if k%2 == 1 {
					coord = offset + j%b
					index = j/b*rank + coord
				}
				part[j] = 0
				if coord < rank && index < len(src) {
					part[j] = src[index]
				}
			}
			out = append(out, part)
		}
		offset += b
	}
	return append(out, c.DeltaY[:], c.DeltaX[:])
}

func (c *linkedCircuit) setRaw(o []opening.TensorOpening, indices [len(linkedTensorNames)]int) {
	v := func(i int) []fr.Element { return o[indices[i]].Values }
	offset := 0
	for i, b := range blocks {
		for j := 0; j < min(b, rank-offset); j++ {
			for k := 0; k < bridgeWidth; k++ {
				c.RawGradA[(offset+j)*bridgeWidth+k] = v(4 + 4*i)[j*bridgeWidth+k]
				c.RawGradB[k*rank+offset+j] = v(5 + 4*i)[k*b+j]
			}
		}
		offset += b
	}
	for j := range c.DeltaY {
		var y, x fr.Element
		for i := range blocks {
			y.Add(&y, &v(deltaStart + 2*i)[j])
			x.Add(&x, &v(deltaStart + 2*i + 1)[j])
		}
		c.DeltaY[j], c.DeltaX[j] = y, x
	}
}
