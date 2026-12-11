package main

import (
	"fmt"
	"math/bits"

	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/std/hash/poseidon2"
)

const (
	aggregationErrorDomain       = 301
	aggregationMultiClientDomain = 302
	defaultAggregationClients    = 2
	maxAggregationClients        = 8
	aggregationWeightBits        = 16
)

type aggregationFactors struct {
	A [rank * outputWidth]frontend.Variable
	B [inputWidth * rank]frontend.Variable
}

type aggregationErrorCircuit struct {
	LowRank       bool              `gnark:"-"`
	Authorization frontend.Variable `gnark:",public"`
	RoundState    [2]frontend.Variable
	ClientIDs     []frontend.Variable
	Weights       []frontend.Variable
	Threshold     frontend.Variable
	Clients       []aggregationFactors
	Candidate     aggregationFactors
}

func newAggregationErrorCircuit(clientCount int) (aggregationErrorCircuit, error) {
	if clientCount < defaultAggregationClients || clientCount > maxAggregationClients {
		return aggregationErrorCircuit{}, fmt.Errorf("aggregation errors require %d–%d clients", defaultAggregationClients, maxAggregationClients)
	}
	return aggregationErrorCircuit{
		ClientIDs: make([]frontend.Variable, clientCount),
		Weights:   make([]frontend.Variable, clientCount),
		Clients:   make([]aggregationFactors, clientCount),
	}, nil
}

func aggregationErrorNormBits(clientCount int) int {
	// Each product entry is at most 2^65 in magnitude at rank <= 8.
	// The residual entry is less than 2 * 2^65 * clientCount * 2^16.
	// Up to 64*64 such squares fit in at most 182 bits for eight clients.
	return 176 + 2*bits.Len(uint(clientCount-1))
}

func aggregationErrorHashShape(clientCount int) []uint64 {
	if clientCount == defaultAggregationClients {
		return []uint64{aggregationErrorDomain}
	}
	return []uint64{aggregationMultiClientDomain, uint64(clientCount)}
}

func (c *aggregationErrorCircuit) Define(api frontend.API) error {
	if !packedStatementTensors || inputWidth > 64 || outputWidth > 64 || rank > 8 {
		return fmt.Errorf("aggregation errors require packed statements, widths at most 64 and rank at most 8")
	}
	clientCount := len(c.Clients)
	if clientCount < defaultAggregationClients || clientCount > maxAggregationClients ||
		len(c.ClientIDs) != clientCount || len(c.Weights) != clientCount {
		return fmt.Errorf("invalid aggregation circuit shape")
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

	fields := make([]frontend.Variable, 0, 6+3*clientCount)
	for _, field := range aggregationErrorHashShape(clientCount) {
		fields = append(fields, field)
	}
	fields = append(fields, c.RoundState[0], c.RoundState[1])
	total := frontend.Variable(0)
	for i, weight := range c.Weights {
		api.ToBinary(weight, aggregationWeightBits)
		api.AssertIsDifferent(weight, 0)
		total = api.Add(total, weight)
		fields = append(fields, c.ClientIDs[i], weight, digest(&c.Clients[i]))
	}
	normBits := aggregationErrorNormBits(clientCount)
	api.ToBinary(c.Threshold, normBits)
	fields = append(fields, digest(&c.Candidate), c.Threshold)
	hasher.Reset()
	hasher.Write(fields...)
	api.AssertIsEqual(hasher.Sum(), c.Authorization)

	// The factors represent R = sum_i w_i B_i A_i - (sum_i w_i) B_g A_g.
	// For Q16 factors the unscaled error is ||R||_F / (sum_i w_i * 2^32).
	inner := (clientCount + 1) * rank
	u := tensor{make([]frontend.Variable, inputWidth*inner), inputWidth, inner}
	v := tensor{make([]frontend.Variable, inner*outputWidth), inner, outputWidth}
	for i, factors := range c.Clients {
		appendAggregationFactors(api, u, v, i, c.Weights[i], &factors)
	}
	appendAggregationFactors(api, u, v, clientCount, api.Neg(total), &c.Candidate)
	var squared frontend.Variable
	if c.LowRank {
		squared = gramAggregationError(api, u, v)
	} else {
		squared = denseAggregationError(api, u, v)
	}
	// Both operands are below 2^normBits, so a negative difference cannot
	// become a small nonnegative integer by reducing modulo BN254.
	api.ToBinary(api.Sub(c.Threshold, squared), normBits)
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
