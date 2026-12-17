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
	aggregationMixedRankDomain   = 303
	defaultAggregationClients    = 2
	maxAggregationClients        = maxRoundClients
	aggregationWeightBits        = 16
)

type aggregationFactors struct {
	A [rank * outputWidth]frontend.Variable
	B [inputWidth * rank]frontend.Variable
}

type aggregationOutputFactors struct {
	A []frontend.Variable
	B []frontend.Variable
}

type aggregationErrorCircuit struct {
	batchRange bool

	// Optional fixed capacities for a specialized Gram circuit. The committed
	// factors keep the original encoding. All omitted entries must be zero.
	activeRanks   []int
	budget        *aggregationBudget
	BlockSize     int               `gnark:"-"`
	LowRank       bool              `gnark:"-"`
	Authorization frontend.Variable `gnark:",public"`
	RoundState    [2]frontend.Variable
	ClientIDs     []frontend.Variable
	Weights       []frontend.Variable
	Threshold     frontend.Variable
	Clients       []aggregationFactors
	Candidate     aggregationOutputFactors
}

// Extra ranks are allowed only for an explicitly compiled minimum-rank
// target. The multi-round transition policy remains independent.
func validOutputRank(k int) bool {
	return k == rank || (k == rank+1 && k <= 16) || (k == minimumOutputRank && k >= 2 && k <= 16)
}

func newAggregationErrorCircuit(clientCount, outputRank int) (aggregationErrorCircuit, error) {
	if clientCount < defaultAggregationClients || clientCount > maxAggregationClients {
		return aggregationErrorCircuit{}, fmt.Errorf("aggregation errors require %d–%d clients", defaultAggregationClients, maxAggregationClients)
	}
	if !validOutputRank(outputRank) {
		return aggregationErrorCircuit{}, fmt.Errorf("unsupported candidate rank %d", outputRank)
	}
	return aggregationErrorCircuit{
		ClientIDs: make([]frontend.Variable, clientCount),
		Weights:   make([]frontend.Variable, clientCount),
		Clients:   make([]aggregationFactors, clientCount),
		Candidate: aggregationOutputFactors{make([]frontend.Variable, outputRank*outputWidth),
			make([]frontend.Variable, inputWidth*outputRank)},
	}, nil
}

func aggregationErrorNormBits(clientCount, outputRank int) int {
	// Each product entry is at most 2^65 in magnitude at rank <= 8.
	// The residual entry is less than 2 * 2^65 * clientCount * 2^16.
	// Up to 64*64 such squares fit in at most 188 bits for sixty-four clients.
	// Either rank nine through sixteen permits one extra bit per residual entry.
	extra := 0
	if max(rank, outputRank) > 8 {
		extra = 2
	}
	// Each doubling of both widths adds two bits to the sum of squares.
	extra += 2 * widthGrowth()
	return 176 + 2*bits.Len(uint(clientCount-1)) + extra
}

func widthGrowth() int {
	return max(0, bits.Len(uint(max(inputWidth, outputWidth)-1))-6)
}

func aggregationErrorHashShape(clientCount, outputRank int) []uint64 {
	if outputRank != rank {
		return []uint64{aggregationMixedRankDomain, uint64(clientCount), rank, uint64(outputRank)}
	}
	if clientCount == defaultAggregationClients {
		return []uint64{aggregationErrorDomain}
	}
	return []uint64{aggregationMultiClientDomain, uint64(clientCount)}
}

func (c *aggregationErrorCircuit) Define(api frontend.API) error {
	if c.batchRange && c.budget == nil {
		return fmt.Errorf("batch check requires packed factors")
	}
	if c.budget != nil {
		if err := c.expandBudget(api); err != nil {
			return err
		}
	}
	if !packedStatementTensors || inputWidth > 512 || outputWidth > 512 || rank > 16 {
		return fmt.Errorf("aggregation errors require packed statements, widths at most 512 and rank at most 16")
	}
	clientCount := len(c.Clients)
	outputRank := len(c.Candidate.A) / outputWidth
	if clientCount < defaultAggregationClients || clientCount > maxAggregationClients ||
		len(c.ClientIDs) != clientCount || len(c.Weights) != clientCount ||
		!validOutputRank(outputRank) ||
		len(c.Candidate.A) != outputRank*outputWidth || len(c.Candidate.B) != inputWidth*outputRank {
		return fmt.Errorf("invalid aggregation circuit shape")
	}
	hasher, err := poseidon2.New(api)
	if err != nil {
		return err
	}
	digest := func(a, b []frontend.Variable, factorRank int, checked bool) frontend.Variable {
		encode := circuitStatementTensor
		if checked {
			encode = encodeCheckedTensor
		}
		hasher.Reset()
		hasher.Write(statementAdapterDomain)
		hasher.Write(encode(api, tensor{a, factorRank, outputWidth})...)
		hasher.Write(encode(api, tensor{b, inputWidth, factorRank})...)
		return hasher.Sum()
	}

	fields := make([]frontend.Variable, 0, 8+3*clientCount)
	for _, field := range aggregationErrorHashShape(clientCount, outputRank) {
		fields = append(fields, field)
	}
	fields = append(fields, c.RoundState[0], c.RoundState[1])
	total := frontend.Variable(0)
	for i, weight := range c.Weights {
		api.ToBinary(weight, aggregationWeightBits)
		api.AssertIsDifferent(weight, 0)
		total = api.Add(total, weight)
		fields = append(fields, c.ClientIDs[i], weight, digest(c.Clients[i].A[:], c.Clients[i].B[:], rank, c.batchRange || (c.budget != nil && len(c.budget.factors.A) != groupBudget*outputWidth)))
	}
	normBits := aggregationErrorNormBits(clientCount, outputRank)
	api.ToBinary(c.Threshold, normBits)
	fields = append(fields, digest(c.Candidate.A, c.Candidate.B, outputRank, c.batchRange), c.Threshold)
	hasher.Reset()
	hasher.Write(fields...)
	api.AssertIsEqual(hasher.Sum(), c.Authorization)

	// The factors represent R = sum_i w_i B_i A_i - (sum_i w_i) B_g A_g.
	// For Q16 factors the unscaled error is ||R||_F / (sum_i w_i * 2^32).
	inner := clientCount*rank + outputRank
	if c.budget != nil {
		inner = len(c.budget.factors.A)/outputWidth + outputRank
	}
	if len(c.activeRanks) != 0 {
		if !c.LowRank || len(c.activeRanks) != clientCount {
			return fmt.Errorf("invalid active ranks")
		}
		inner = outputRank
		for _, r := range c.activeRanks {
			if r < 1 || r > rank {
				return fmt.Errorf("invalid active rank")
			}
			inner += r
		}
	}
	u := tensor{make([]frontend.Variable, inputWidth*inner), inputWidth, inner}
	v := tensor{make([]frontend.Variable, inner*outputWidth), inner, outputWidth}
	offset := 0
	if c.budget != nil {
		f := c.budget.factors
		offset = inner - outputRank
		appendAggregationFactors(api, u, v, 0, offset, 1, f.A, f.B)
	} else {
		for i, factors := range c.Clients {
			r := rank
			if len(c.activeRanks) != 0 {
				r = c.activeRanks[i]
			}
			b := factors.B[:]
			if r < rank {
				for _, x := range factors.A[r*outputWidth:] {
					api.AssertIsEqual(x, 0)
				}
				b = make([]frontend.Variable, 0, r*inputWidth)
				for j := 0; j < inputWidth; j++ {
					row := factors.B[j*rank : (j+1)*rank]
					b = append(b, row[:r]...)
					for _, x := range row[r:] {
						api.AssertIsEqual(x, 0)
					}
				}
			}
			appendAggregationFactors(api, u, v, offset, r, c.Weights[i], factors.A[:r*outputWidth], b)
			offset += r
		}
	}
	// expandBudget already constrains each of the four weights to one.
	if c.budget != nil && inner-outputRank == 11 {
		total = 4
	}
	appendAggregationFactors(api, u, v, offset, outputRank, api.Neg(total), c.Candidate.A, c.Candidate.B)
	var squared frontend.Variable
	if c.BlockSize != 0 {
		if !c.LowRank || c.BlockSize < 1 || c.BlockSize > inner {
			return fmt.Errorf("invalid Gram tile")
		}
		squared = blockGramAggregationError(api, u, v, c.BlockSize)
	} else if c.LowRank {
		squared = gramAggregationError(api, u, v)
	} else {
		squared = denseAggregationError(api, u, v)
	}
	// Both operands are below 2^normBits, so a negative difference cannot
	// become a small nonnegative integer by reducing modulo BN254.
	api.ToBinary(api.Sub(c.Threshold, squared), normBits)
	return nil
}

func appendAggregationFactors(api frontend.API, u, v tensor, offset, factorRank int, weight frontend.Variable, a, b []frontend.Variable) {
	for row := range u.rows {
		for col := range factorRank {
			u.values[row*u.cols+offset+col] = api.Mul(weight, b[row*factorRank+col])
		}
	}
	copy(v.values[offset*v.cols:], a)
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
			squared = api.Add(squared, gramEntry(api, u, v, i, j))
		}
	}
	return squared
}

func gramEntry(api frontend.API, u, v tensor, i, j int) frontend.Variable {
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
	return product
}
