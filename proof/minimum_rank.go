package main

import (
	"fmt"
	"math/big"

	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/frontend"
)

const maxDirections = minimumOutputRank - 1 + minimumTerms

type minimumRankCircuit struct {
	Upper  aggregationErrorCircuit
	Q      [outputWidth * maxDirections]frontend.Variable
	Bounds [minimumTerms]frontend.Variable
}

func (c *minimumRankCircuit) Define(api frontend.API) error {
	u := &c.Upper
	if (rank != 4 && rank != 5 && rank != 8) || inputWidth != outputWidth || inputWidth < 64 || inputWidth > 512 || (len(u.Clients) != 4 && len(u.Clients) != 8) || len(u.Candidate.A) != minimumOutputRank*outputWidth || !u.LowRank {
		return fmt.Errorf("expected four or eight clients, square width 64 to 512 and a rank 4, 5 or 8 input with the compiled output rank")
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
	return constrainTail(api, q, y, c.Bounds[:], u.Threshold, len(u.Clients))
}

// Only store the upper triangle. The diagonal-dominance loop uses
// each off-diagonal entry once for both incident rows.
func tailGram(api frontend.API, x tensor) tensor {
	if !triangularTail {
		return mul(api, x.transpose(), x)
	}
	g := tensor{make([]frontend.Variable, x.cols*x.cols), x.cols, x.cols}
	for i := range x.cols {
		for j := i; j < x.cols; j++ {
			v := frontend.Variable(0)
			for t := range x.rows {
				v = api.Add(v, api.Mul(x.at(t, i), x.at(t, j)))
			}
			g.values[i*x.cols+j] = v
		}
	}
	return g
}

// For every nonzero b_k prove strict diagonal dominance with positive
// diagonal on Q_k^T(M^T M-b_k I)Q_k. Thus sigma_k^2>b_k by min-max.
// A zero term uses only sigma_k^2 >= 0. The sum lower-bounds SSE below the candidate rank.
func constrainTail(api frontend.API, q, y tensor, bounds []frontend.Variable, threshold frontend.Variable, clients int) error {
	g := tailGram(api, y)
	h := tailGram(api, q)
	// At width 64 with four clients, |M_ij| <= 2^67, |Q_ij| <= 2^26, |Y_ij| <= 2^99.
	// |g_ij| <= 2^204, |b*h_ij| < 2^122. Signed differences
	// and row sums fit in 210 bits, strictly below the BN254 modulus.
	// Keep the historical rank-4 layout unchanged (|g_ij| <= 2^202).
	signBit := 204
	if rank > 4 {
		signBit = 206
	}
	// Doubling d multiplies the bound on Y by 2 and Y^T Y by 8.
	// At d=512, signBit<=215 and the margin uses 219 bits (< BN254).
	growth := 3 * widthGrowth()
	// Doubling the clients doubles Y, so the Gram entries and row
	// margins require two more bits. The widest margin is 221 bits.
	if clients == 8 {
		growth += 2
	}
	signBit += growth
	bias := new(big.Int).Lsh(big.NewInt(1), uint(signBit))
	total := frontend.Variable(0)
	for t, b := range bounds {
		api.ToBinary(b, 64)
		total = api.Add(total, b)
		active := api.Sub(1, api.IsZero(b))
		k := minimumOutputRank + t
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
			api.ToBinary(api.Mul(active, margins[i]), 210+growth)
		}
	}
	// Threshold is already unsigned and at most 190 bits.
	// Allow up to ten 64-bit terms while preserving existing key layouts.
	sumBits := 66
	if minimumTerms > 4 {
		sumBits = 67
	}
	if minimumTerms > 8 {
		sumBits = 68
	}
	api.ToBinary(api.Sub(total, threshold, 1), sumBits)
	return nil
}

func setupMinimumRank(keys string, clients int) error {
	u, err := aggregationErrorForMode("low-rank", clients, minimumOutputRank)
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
	if err := readRoundJSON(lower, 512*outputWidth, &data); err != nil {
		return err
	}
	n := len(data.Bounds)
	if n < 1 || n > minimumTerms || len(data.Columns) != outputWidth {
		return fmt.Errorf("invalid lower witness shape")
	}
	return proveAggregationErrorWith(plan, witness, output, func(base frontend.Circuit, _ *decoderProfile) (groth16.Proof, error) {
		u := base.(*aggregationErrorCircuit)
		if (len(u.Clients) != 4 && len(u.Clients) != 8) || len(u.Candidate.A) != minimumOutputRank*outputWidth || (rank != 4 && rank != 5 && rank != 8) {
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
			if len(row) != minimumOutputRank-1+n {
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
