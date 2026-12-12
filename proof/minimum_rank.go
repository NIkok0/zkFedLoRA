package main

import (
	"fmt"
	"math/big"

	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/frontend"
)

const maxDirections = rank + minimumTerms

type minimumRankCircuit struct {
	Upper  aggregationErrorCircuit
	Q      [outputWidth * maxDirections]frontend.Variable
	Bounds [minimumTerms]frontend.Variable
}

func (c *minimumRankCircuit) Define(api frontend.API) error {
	u := &c.Upper
	if (rank != 4 && rank != 8) || inputWidth != 64 || outputWidth != 64 || len(u.Clients) != 4 || len(u.Candidate.A) != (rank+1)*outputWidth || !u.LowRank {
		return fmt.Errorf("expected four clients, width 64 and a rank 4 or 8 lift")
	}
	if err := u.Define(api); err != nil {
		return err
	}
	for _, w := range u.Weights {
		api.AssertIsEqual(w, 1)
	}
	// The upper relation range-checks all signed int32 factors and binds the
	// threshold and candidate. Compute Y=M Q without materializing M.
	for _, v := range c.Q {
		biasedBits(api, v, 27)
	}
	q := tensor{c.Q[:], outputWidth, maxDirections}
	var y tensor
	for i, f := range u.Clients {
		x := mul(api, tensor{f.B[:], inputWidth, rank}, mul(api, tensor{f.A[:], rank, outputWidth}, q))
		if i == 0 {
			y = x
		} else {
			for j, v := range x.values {
				y.values[j] = api.Add(y.values[j], v)
			}
		}
	}
	return constrainTail(api, q, y, c.Bounds[:], u.Threshold)
}

// For every nonzero b_k prove strict diagonal dominance with positive
// diagonal on Q_k^T(M^T M-b_k I)Q_k. Thus sigma_k^2>b_k by min-max.
// A zero term uses only sigma_k^2 >= 0. The sum lower-bounds rank-r SSE.
func constrainTail(api frontend.API, q, y tensor, bounds []frontend.Variable, threshold frontend.Variable) error {
	g := mul(api, y.transpose(), y)
	h := mul(api, q.transpose(), q)
	// |M_ij| <= 2^67, |Q_ij| <= 2^26, |Y_ij| <= 2^99.
	// |g_ij| <= 2^204, |b*h_ij| < 2^122. Signed differences
	// and row sums fit in 210 bits, strictly below the BN254 modulus.
	// Keep the historical rank-4 layout unchanged (|g_ij| <= 2^202).
	signBit := 204
	if rank == 8 {
		signBit = 206
	}
	bias := new(big.Int).Lsh(big.NewInt(1), uint(signBit))
	total := frontend.Variable(0)
	for t, b := range bounds {
		api.ToBinary(b, 64)
		total = api.Add(total, b)
		active := api.Sub(1, api.IsZero(b))
		k := rank + 1 + t
		margins := make([]frontend.Variable, k)
		for i := range k {
			idx := i*g.cols + i
			margins[i] = api.Sub(g.values[idx], api.Mul(b, h.values[idx]), 1)
		}
		for i := range k {
			for j := i + 1; j < k; j++ {
				idx := i*g.cols + j
				entry := api.Sub(g.values[idx], api.Mul(b, h.values[idx]))
				sign := api.ToBinary(api.Add(entry, bias), signBit+1)[signBit]
				abs := api.Select(sign, entry, api.Neg(entry))
				margins[i] = api.Sub(margins[i], abs)
				margins[j] = api.Sub(margins[j], abs)
			}
			api.ToBinary(api.Mul(active, margins[i]), 210)
		}
	}
	// Threshold is already unsigned and at most 182 bits.
	api.ToBinary(api.Sub(total, threshold, 1), 66)
	return nil
}

func setupMinimumRank(keys string) error {
	u, err := aggregationErrorForMode("low-rank", 4, rank+1)
	if err != nil {
		return err
	}
	return setup(keys, &minimumRankCircuit{Upper: u})
}

func proveMinimumRank(keys, plan, witness, lower, output string) error {
	var data struct {
		Columns [][]int64 `json:"columns"`
		Bounds  []uint64  `json:"bounds"`
	}
	if err := readRoundJSON(lower, 32768, &data); err != nil {
		return err
	}
	n := len(data.Bounds)
	if n < 1 || n > minimumTerms || len(data.Columns) != outputWidth {
		return fmt.Errorf("invalid lower witness shape")
	}
	return proveAggregationErrorWith(plan, witness, output, func(base frontend.Circuit, _ *decoderProfile) (groth16.Proof, error) {
		u := base.(*aggregationErrorCircuit)
		if len(u.Clients) != 4 || len(u.Candidate.A) != (rank+1)*outputWidth || (rank != 4 && rank != 8) {
			return nil, fmt.Errorf("unexpected minimum rank plan")
		}
		c := minimumRankCircuit{Upper: *u}
		for i := range c.Bounds {
			c.Bounds[i] = 0
			if i < n {
				c.Bounds[i] = data.Bounds[i]
			}
		}
		for i, row := range data.Columns {
			if len(row) != rank+n {
				return nil, fmt.Errorf("wrong number of directions")
			}
			for j := range maxDirections {
				c.Q[i*maxDirections+j] = 0
				if j < len(row) {
					c.Q[i*maxDirections+j] = row[j]
				}
			}
		}
		return proveGroth16(keys, &c)
	})
}
