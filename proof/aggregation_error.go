package main

import (
	"fmt"

	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/std/hash/poseidon2"
)

const (
	aggregationErrorDomain = 301
	aggregationClientCount = 2
	aggregationWeightBits  = 16
	// At rank <= 8 each factor product entry has magnitude at most 2^65.
	// Two 16-bit weights sum to less than 2^17, so the residual numerator
	// entry has magnitude less than 2^83. Summing its squares over at most
	// 64*64 entries gives a norm below 2^178, safely below the BN254 modulus.
	aggregationNormBits = 178
)

type aggregationFactors struct {
	A [rank * outputWidth]frontend.Variable
	B [inputWidth * rank]frontend.Variable
}

type aggregationErrorCircuit struct {
	LowRank       bool              `gnark:"-"`
	Authorization frontend.Variable `gnark:",public"`
	RoundState    [2]frontend.Variable
	ClientIDs     [aggregationClientCount]frontend.Variable
	Weights       [aggregationClientCount]frontend.Variable
	Threshold     frontend.Variable
	Clients       [aggregationClientCount]aggregationFactors
	Candidate     aggregationFactors
}

func (c *aggregationErrorCircuit) Define(api frontend.API) error {
	if !packedStatementTensors || inputWidth > 64 || outputWidth > 64 || rank > 8 {
		return fmt.Errorf("aggregation errors require packed statements, widths at most 64 and rank at most 8")
	}
	hasher, err := poseidon2.New(api)
	if err != nil {
		return err
	}
	digest := func(factors *aggregationFactors) frontend.Variable {
		hasher.Reset()
		hasher.Write(statementAdapterDomain)
		hasher.Write(circuitStatementTensor(api, tensor{factors.A[:], rank, outputWidth})...)
		hasher.Write(circuitStatementTensor(api, tensor{factors.B[:], inputWidth, rank})...)
		return hasher.Sum()
	}

	fields := []frontend.Variable{aggregationErrorDomain, c.RoundState[0], c.RoundState[1]}
	total := frontend.Variable(0)
	for i, weight := range c.Weights {
		api.ToBinary(weight, aggregationWeightBits)
		api.AssertIsDifferent(weight, 0)
		total = api.Add(total, weight)
		fields = append(fields, c.ClientIDs[i], weight, digest(&c.Clients[i]))
	}
	api.ToBinary(c.Threshold, aggregationNormBits)
	fields = append(fields, digest(&c.Candidate), c.Threshold)
	hasher.Reset()
	hasher.Write(fields...)
	api.AssertIsEqual(hasher.Sum(), c.Authorization)

	// The factors represent R = sum_i w_i B_i A_i - (sum_i w_i) B_g A_g.
	// For Q16 factors the unscaled error is ||R||_F / (sum_i w_i * 2^32).
	const inner = (aggregationClientCount + 1) * rank
	u := tensor{make([]frontend.Variable, inputWidth*inner), inputWidth, inner}
	v := tensor{make([]frontend.Variable, inner*outputWidth), inner, outputWidth}
	for i, factors := range c.Clients {
		appendAggregationFactors(api, u, v, i, c.Weights[i], &factors)
	}
	appendAggregationFactors(api, u, v, aggregationClientCount, api.Neg(total), &c.Candidate)
	var squared frontend.Variable
	if c.LowRank {
		squared = gramAggregationError(api, u, v)
	} else {
		squared = denseAggregationError(api, u, v)
	}
	// Both operands are bounded below 2^178. A negative integer difference
	// cannot become a small nonnegative integer by reducing modulo BN254.
	api.ToBinary(api.Sub(c.Threshold, squared), aggregationNormBits)
	return nil
}

func appendAggregationFactors(api frontend.API, u, v tensor, index int, weight frontend.Variable, factors *aggregationFactors) {
	for row := range u.rows {
		for col := range rank {
			u.values[row*u.cols+index*rank+col] = api.Mul(weight, factors.B[row*rank+col])
		}
	}
	copy(v.values[index*rank*v.cols:], factors.A[:])
}

func denseAggregationError(api frontend.API, u, v tensor) frontend.Variable {
	squared := frontend.Variable(0)
	for _, value := range mul(api, u, v).values {
		squared = api.Add(squared, api.Mul(value, value))
	}
	return squared
}

func gramAggregationError(api frontend.API, u, v tensor) frontend.Variable {
	squared := frontend.Variable(0)
	for i := range u.cols {
		for j := i; j < u.cols; j++ {
			left, right := frontend.Variable(0), frontend.Variable(0)
			for row := range u.rows {
				left = api.Add(left, api.Mul(u.at(row, i), u.at(row, j)))
			}
			for col := range v.cols {
				right = api.Add(right, api.Mul(v.at(i, col), v.at(j, col)))
			}
			product := api.Mul(left, right)
			if i != j {
				product = api.Mul(2, product)
			}
			squared = api.Add(squared, product)
		}
	}
	return squared
}
