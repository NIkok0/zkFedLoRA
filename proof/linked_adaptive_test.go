//go:build zkfed_layout

package main

import (
	"testing"

	"zkfedlora/proof/opening"
)

func TestAdaptiveHeader(t *testing.T) {
	l, err := opening.ChooseLayout(batch, bridgeWidth, rank)
	if err != nil {
		t.Fatal(err)
	}
	_, header, err := l.Sizes()
	if err != nil || header != linkedHeaderSize {
		t.Fatalf("header %d actual %d: %v", header, linkedHeaderSize, err)
	}
	p, err := linkedMatrixSystem()
	if err != nil {
		t.Fatal(err)
	}
	if _, err = bridgeIndices(p.TensorNames()); err != nil {
		t.Fatal(err)
	}
	// The circuit must bind padding even when the logical rank is just
	// below the physical capacity. Mark every real coordinate nonzero.
	c := linkedCircuit{}
	for i := range c.Step.A {
		c.Step.A[i], c.RawGradA[i] = 1, 1
	}
	for i := range c.Step.B {
		c.Step.B[i], c.RawGradB[i] = 1, 1
	}
	trace := c.trace()
	offset := 0
	for i, b := range blocks {
		for k := 0; k < 4; k++ {
			for j, x := range trace[2+i*4+k] {
				col := j / bridgeWidth
				if k%2 == 1 {
					col = j % b
				}
				want := 0
				if offset+col < rank {
					want = 1
				}
				if x != want {
					t.Fatalf("block %d tensor %d position %d", i, k, j)
				}
			}
		}
		offset += b
	}
}
