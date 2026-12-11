package main

import (
	"fmt"
	"math"
	"math/big"

	"github.com/consensys/gnark/constraint/solver"
	"github.com/consensys/gnark/frontend"
)

const (
	decoderExpFractionBits = 44
	decoderExpScale        = 1 << decoderExpFractionBits
	// Eight scores, each less than 2*decoderExpScale, give a doubled
	// normalizer below 2^(decoderExpFractionBits+5).
	decoderRemainderBits = decoderExpFractionBits + 5
)

func init() {
	if batch == 8 {
		solver.RegisterHint(attentionQuoRem)
	}
}

func decoderExpWeight(queryToken, keyToken, queryPosition, keyPosition int) int64 {
	dot := tokenEmbedding(queryToken, queryPosition, 0)*tokenEmbedding(keyToken, keyPosition, 0) +
		tokenEmbedding(queryToken, queryPosition, 1)*tokenEmbedding(keyToken, keyPosition, 1)
	weight := int64(math.Round(decoderExpScale * math.Exp(float64(dot)/(scale*scale*math.Sqrt2))))
	if weight <= 0 || weight >= 2*decoderExpScale {
		panic("decoder score outside the fixed attention bound")
	}
	return weight
}

func decoderFixedAttentionRow(tokens []int) []int64 {
	last := len(tokens) - 1
	weights := make([]int64, len(tokens))
	var total int64
	for col, token := range tokens {
		weights[col] = decoderExpWeight(tokens[last], token, last, col)
		total += weights[col]
	}
	remaining := int64(scale)
	for col, weight := range weights[:last] {
		weights[col] = (2*scale*weight + total) / (2 * total)
		remaining -= weights[col]
	}
	weights[last] = remaining
	return weights
}

func attentionQuoRem(_ *big.Int, inputs, outputs []*big.Int) error {
	if inputs[1].Sign() <= 0 {
		return fmt.Errorf("invalid attention normalizer")
	}
	outputs[0].QuoRem(inputs[0], inputs[1], outputs[1])
	return nil
}

func selectedExp(api frontend.API, choices [decoderTokens][decoderVocab]frontend.Variable, row, col int) frontend.Variable {
	value := frontend.Variable(0)
	if row == col {
		for token, chosen := range choices[row] {
			value = api.Add(value, api.Mul(chosen, decoderExpWeight(token, token, row, col)))
		}
		return value
	}
	for query, chooseQuery := range choices[row] {
		keyValue := frontend.Variable(0)
		for key, chooseKey := range choices[col] {
			keyValue = api.Add(keyValue, api.Mul(chooseKey, decoderExpWeight(query, key, row, col)))
		}
		value = api.Add(value, api.Mul(chooseQuery, keyValue))
	}
	return value
}

func circuitFixedAttention(api frontend.API, choices [decoderTokens][decoderVocab]frontend.Variable) (tensor, error) {
	values := make([]frontend.Variable, batch*batch)
	for i := range values {
		values[i] = 0
	}
	values[0] = scale
	for row := 1; row < batch; row++ {
		exps := make([]frontend.Variable, row+1)
		total := frontend.Variable(0)
		for col := range exps {
			exps[col] = selectedExp(api, choices, row, col)
			total = api.Add(total, exps[col])
		}
		normalizer := api.Mul(2, total)
		remaining := frontend.Variable(scale)
		for col, weight := range exps[:row] {
			// Floor((2*scale*weight + total)/(2*total)) rounds half up.
			// The two range checks enforce 0 <= remainder < normalizer.
			numerator := api.Add(api.Mul(2*scale, weight), total)
			hint, err := api.Compiler().NewHint(attentionQuoRem, 2, numerator, normalizer)
			if err != nil {
				return tensor{}, err
			}
			quotient, remainder := hint[0], hint[1]
			api.ToBinary(quotient, fractionBits+1)
			api.ToBinary(remainder, decoderRemainderBits)
			api.ToBinary(api.Sub(normalizer, remainder, 1), decoderRemainderBits)
			api.AssertIsEqual(numerator, api.Add(api.Mul(normalizer, quotient), remainder))
			values[row*batch+col] = quotient
			remaining = api.Sub(remaining, quotient)
		}
		api.ToBinary(remaining, fractionBits+1)
		values[row*batch+row] = remaining
	}
	return tensor{values, batch, batch}, nil
}
