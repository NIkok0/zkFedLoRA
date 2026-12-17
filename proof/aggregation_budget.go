package main

import (
	"fmt"
	"github.com/consensys/gnark/frontend"
)

const groupBudget = 19

// The wrapper supplies a compact witness and the authenticated policy limb.
// The same packed coordinates feed both Gram and the padded adapter digests.
type aggregationBudget struct {
	factors aggregationOutputFactors
	tag     frontend.Variable
}

func (c *aggregationErrorCircuit) expandBudget(api frontend.API) error {
	f := c.budget.factors
	capacity := len(f.A) / outputWidth
	if rank != 8 || !c.LowRank || c.BlockSize != 0 || len(c.activeRanks) != 0 || len(c.Clients) != 0 || len(c.Weights) != 4 || (capacity != 11 && capacity != 16 && capacity != 24 && capacity != groupBudget) || len(f.A) != capacity*outputWidth || len(f.B) != capacity*inputWidth {
		return fmt.Errorf("invalid budget shape")
	}
	bits := api.ToBinary(c.budget.tag, 128)
	c.Clients = make([]aggregationFactors, 4)
	start := frontend.Variable(0)
	for i := range c.Clients {
		api.AssertIsEqual(c.Weights[i], 1)
		lo, hi := bits[2*i], bits[2*i+1]
		either, both := api.Or(lo, hi), api.And(lo, hi)
		active := []frontend.Variable{1, 1, either, either, hi, both, both, both}
		dst := &c.Clients[i]
		for j := range dst.A {
			dst.A[j] = 0
		}
		for j := range dst.B {
			dst.B[j] = 0
		}
		// Each preceding client consumes 2..8 lanes. Reserve at least two
		// lanes for every remaining client. Active lanes form one contiguous prefix.
		for off := 2 * i; off <= 8*i && off < capacity-2*(3-i); off++ {
			match := api.IsZero(api.Sub(start, off))
			for j, on := range active {
				if off+j >= capacity-2*(3-i) {
					break
				}
				gate := api.Mul(match, on)
				for k := 0; k < outputWidth; k++ {
					idx := j*outputWidth + k
					dst.A[idx] = api.Add(dst.A[idx], api.Mul(gate, f.A[(off+j)*outputWidth+k]))
				}
				for k := 0; k < inputWidth; k++ {
					idx := k*rank + j
					dst.B[idx] = api.Add(dst.B[idx], api.Mul(gate, f.B[k*capacity+off+j]))
				}
			}
		}
		start = api.Add(start, api.Lookup2(lo, hi, 2, 4, 5, 8))
	}
	if capacity == groupBudget {
		api.AssertIsEqual(start, groupBudget)
		return nil
	}
	// A one-hot sum simultaneously constrains the allowed interval and
	// gives a reusable zero mask for every unused A row and B column.
	lower := 8
	if capacity == 24 {
		lower = 17
	}
	inactive := frontend.Variable(0)
	for j := lower; j <= capacity; j++ {
		inactive = api.Add(inactive, api.IsZero(api.Sub(start, j)))
		if j < capacity {
			for k := 0; k < outputWidth; k++ {
				api.AssertIsEqual(api.Mul(inactive, f.A[j*outputWidth+k]), 0)
			}
			for k := 0; k < inputWidth; k++ {
				api.AssertIsEqual(api.Mul(inactive, f.B[k*capacity+j]), 0)
			}
		}
	}
	api.AssertIsEqual(inactive, 1)
	// Range check before expanding. Each committed digit is then either
	// a checked digit or a literal zero by the unique prefix offsets.
	for _, values := range [][]frontend.Variable{f.A, f.B} {
		for _, v := range values {
			biasedBits(api, v, valueBits)
		}
	}
	return nil
}
