package main

import (
	"fmt"
	"math"
	"math/big"

	"github.com/consensys/gnark/frontend"
)

const (
	decoderVocab  = 4
	decoderTokens = batch + 1
	decoderHidden = 2
	// Every rounded attention, projection, FFN and head output has one trace entry.
	decoderTraceSize = batch*(3*outputWidth+4*inputWidth+2*decoderHidden+decoderVocab) + 1
)

var decoderEmbeddings = widenWeights([]int64{
	scale / 2, -scale / 4, scale / 8, -scale / 4, scale / 2, 0,
	scale / 4, scale / 8, -scale / 2, -scale / 2, -scale / 4, scale / 2,
}, 3, decoderVocab, inputWidth, 1)
var decoderPosition = widenWeights([]int64{0, 0, 0, scale / 8, -scale / 8, scale / 8}, 3, batch, inputWidth, 2)

// Entry i,j is the second row's Q16 attention weight for token zero,
// with tokens i,j at positions zero and one. Q and K select coordinates 0 and 1.
var decoderAttention = [decoderVocab][decoderVocab]int64{
	{31321, 29162, 33311, 28449},
	{22942, 33492, 30059, 28449},
	{27916, 31140, 32225, 27916},
	{24277, 30599, 28984, 32768},
}

var decoderOutput = widenWeights([]int64{
	scale / 2, 0, -scale / 4, 0, scale / 2, scale / 4,
	scale / 4, -scale / 4, scale / 2, -scale / 4, scale / 8, scale / 4,
}, 3, outputWidth, inputWidth, 3)
var decoderUp = widenWeights([]int64{scale / 2, -scale / 8, -scale / 4, scale / 2, scale / 4, scale / 4},
	decoderHidden, inputWidth, decoderHidden, 4)
var decoderDown = widenWeights([]int64{scale / 2, 0, -scale / 4, scale / 4, scale / 2, scale / 4},
	3, decoderHidden, inputWidth, 5)
var decoderHead = widenWeights([]int64{
	scale / 2, -scale / 2, scale / 4, 0, scale / 4, scale / 2, 0, -scale / 4, 0, scale / 4, scale / 2, -scale / 2,
}, decoderVocab, inputWidth, decoderVocab, 6)

// Retain the original coefficients and populate additional coordinates with
// small signed Q16 values. This deterministic model is for synthetic fixtures.
func widenWeights(original []int64, oldCols, rows, cols, seed int) []int64 {
	oldRows := len(original) / oldCols
	values := make([]int64, rows*cols)
	for i := 0; i < rows; i++ {
		for j := 0; j < cols; j++ {
			if i < oldRows && j < oldCols {
				values[i*cols+j] = original[i*oldCols+j]
				continue
			}
			coefficient := (7*i+11*j+3*i*j+seed)%17 - 8
			if coefficient >= 0 {
				coefficient++
			}
			values[i*cols+j] = int64(coefficient) * (scale / 64)
		}
	}
	return values
}

func tokenEmbedding(token, position, column int) int64 {
	return decoderEmbeddings[token*inputWidth+column] + decoderPosition[position*inputWidth+column]
}

func decoderAttentionRow(tokens []int) []int64 {
	switch len(tokens) {
	case 1:
		return []int64{scale}
	case 2:
		weight := decoderAttention[tokens[0]][tokens[1]]
		return []int64{weight, scale - weight}
	}
	queryPosition := len(tokens) - 1
	query := tokens[queryPosition]
	exps := make([]float64, len(tokens))
	total := 0.0
	for pos, token := range tokens {
		dot := tokenEmbedding(query, queryPosition, 0)*tokenEmbedding(token, pos, 0) +
			tokenEmbedding(query, queryPosition, 1)*tokenEmbedding(token, pos, 1)
		exps[pos] = math.Exp(float64(dot) / (scale * scale * math.Sqrt2))
		total += exps[pos]
	}
	weights := make([]int64, len(tokens))
	remaining := int64(scale)
	for pos := 0; pos < queryPosition; pos++ {
		weights[pos] = int64(math.Round(scale * exps[pos] / total))
		remaining -= weights[pos]
	}
	weights[queryPosition] = remaining
	return weights
}

func constantTensor(values []int64, rows, cols int) tensor {
	result := tensor{make([]frontend.Variable, len(values)), rows, cols}
	for i, value := range values {
		result.values[i] = value
	}
	return result
}

// decoderArithmetic evaluates the same graph over the CPU and over circuit
// variables. Each rounded quotient is an explicit witness in execution order.
type decoderArithmetic struct {
	api    frontend.API
	trace  []frontend.Variable
	offset int
	err    error
}

func (a *decoderArithmetic) add(x, y frontend.Variable) frontend.Variable {
	if a.api != nil {
		return a.api.Add(x, y)
	}
	return x.(int64) + y.(int64)
}

func (a *decoderArithmetic) sub(x, y frontend.Variable) frontend.Variable {
	if a.api != nil {
		return a.api.Sub(x, y)
	}
	return x.(int64) - y.(int64)
}

func (a *decoderArithmetic) gate(x, positive frontend.Variable) frontend.Variable {
	if a.api != nil {
		return a.api.Mul(x, positive)
	}
	return x.(int64) * positive.(int64)
}

func (a *decoderArithmetic) positive(x frontend.Variable) frontend.Variable {
	if a.api != nil {
		bits := biasedBits(a.api, x, valueBits)
		return a.api.Mul(bits[valueBits-1], a.api.Sub(1, a.api.IsZero(x)))
	}
	if x.(int64) > 0 {
		return int64(1)
	}
	return int64(0)
}

func (a *decoderArithmetic) dot(left, right []frontend.Variable, shift uint) frontend.Variable {
	if a.api != nil {
		raw := frontend.Variable(0)
		for i, value := range left {
			raw = a.api.Add(raw, a.api.Mul(value, right[i]))
		}
		q := a.trace[a.offset]
		a.offset++
		enforceRescale(a.api, raw, q, int(shift))
		return q
	}
	var raw, term big.Int
	for i, value := range left {
		term.Mul(big.NewInt(value.(int64)), big.NewInt(right[i].(int64)))
		raw.Add(&raw, &term)
	}
	raw.Add(&raw, big.NewInt(1<<(shift-1)))
	raw.Rsh(&raw, shift)
	q := raw.Int64()
	if !raw.IsInt64() || q < -(1<<(valueBits-1)) || q >= 1<<(valueBits-1) {
		a.err = fmt.Errorf("decoder quotient outside signed %d-bit range", valueBits)
		q = 0
	}
	a.trace = append(a.trace, q)
	return q
}

func (a *decoderArithmetic) product(left, right tensor) tensor {
	columns := right.transpose()
	result := tensor{make([]frontend.Variable, left.rows*right.cols), left.rows, right.cols}
	for i := 0; i < left.rows; i++ {
		for j := 0; j < right.cols; j++ {
			result.values[i*right.cols+j] = a.dot(left.values[i*left.cols:(i+1)*left.cols],
				columns.values[j*right.rows:(j+1)*right.rows], fractionBits)
		}
	}
	return result
}

func (a *decoderArithmetic) addRows(left, right tensor) tensor {
	result := tensor{make([]frontend.Variable, len(left.values)), left.rows, left.cols}
	for i := range result.values {
		result.values[i] = a.add(left.values[i], right.values[i])
	}
	return result
}

func (a *decoderArithmetic) backwards(x, y, attn, labels tensor) tensor {
	output := constantTensor(decoderOutput, outputWidth, inputWidth)
	up := constantTensor(decoderUp, inputWidth, decoderHidden)
	down := constantTensor(decoderDown, decoderHidden, inputWidth)
	head := constantTensor(decoderHead, inputWidth, decoderVocab)
	h := a.addRows(x, a.product(a.product(attn, y), output))
	hidden := a.product(h, up)
	active := tensor{make([]frontend.Variable, len(hidden.values)), hidden.rows, hidden.cols}
	gates := make([]frontend.Variable, len(hidden.values))
	for i, value := range hidden.values {
		gates[i] = a.positive(value)
		active.values[i] = a.gate(value, gates[i])
	}
	decoderOutput := a.addRows(h, a.product(active, down))
	logits := a.product(decoderOutput, head)
	errorTerms := tensor{make([]frontend.Variable, len(logits.values)), logits.rows, logits.cols}
	for i, value := range logits.values {
		errorTerms.values[i] = a.sub(value, labels.values[i])
	}
	// Q16 half-squared loss. As in the trainer, gradients use straight-through rounding.
	a.dot(errorTerms.values, errorTerms.values, fractionBits+1)

	dOutput := a.product(errorTerms, head.transpose())
	dHidden := a.product(dOutput, down.transpose())
	for i, value := range dHidden.values {
		dHidden.values[i] = a.gate(value, gates[i])
	}
	dH := a.addRows(dOutput, a.product(dHidden, up.transpose()))
	return a.product(attn.transpose(), a.product(dH, output.transpose()))
}
