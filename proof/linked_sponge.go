package main

import (
	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	nativePoseidon "github.com/consensys/gnark-crypto/ecc/bn254/fr/poseidon2"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/std/hash/poseidon2"
	circuitPoseidon "github.com/consensys/gnark/std/permutation/poseidon2"
)

const (
	bridgeSpongeWidth         = 4
	bridgeSpongeRate          = bridgeSpongeWidth - 1
	bridgeSpongeFullRounds    = 8
	bridgeSpongePartialRounds = 56
)

// This bridge encoding absorbs domain-tagged field elements with a trailing
// one followed by zeros to the next rate boundary. Even an aligned message
// absorbs a delimiter block. The last state word belongs to the capacity.
func bridgeSpongeDigest[T any](fields []T, zero, one T, add func(T, T) T, permute func([]T) error) T {
	state := [bridgeSpongeWidth]T{zero, zero, zero, zero}
	for start := 0; start <= len(fields); start += bridgeSpongeRate {
		for i, value := range fields[start:min(start+bridgeSpongeRate, len(fields))] {
			state[i] = add(state[i], value)
		}
		if tail := len(fields) - start; tail < bridgeSpongeRate {
			state[tail] = add(state[tail], one)
		}
		// The permutation always receives its configured state width.
		if err := permute(state[:]); err != nil {
			panic(err)
		}
	}
	return state[0]
}

func nativeBridgeDigest(fields []fr.Element) fr.Element {
	if !spongeBridge {
		h := nativePoseidon.NewHasher()
		h.WriteElements(fields...)
		return h.SumDigest()
	}
	permutation := nativePoseidon.NewPermutation(bridgeSpongeWidth, bridgeSpongeFullRounds, bridgeSpongePartialRounds)
	return bridgeSpongeDigest(fields, fr.Element{}, fr.One(), func(left, right fr.Element) fr.Element {
		return *left.Add(&left, &right)
	}, permutation.Permutation)
}

type bridgeCircuitHasher interface {
	Write(...frontend.Variable)
	Sum() frontend.Variable
}

type circuitBridgeSponge struct {
	api         frontend.API
	permutation *circuitPoseidon.Permutation
	fields      []frontend.Variable
}

func newBridgeCircuitHasher(api frontend.API) (bridgeCircuitHasher, error) {
	if !spongeBridge {
		return poseidon2.New(api)
	}
	permutation, err := circuitPoseidon.NewPoseidon2FromParameters(api, bridgeSpongeWidth,
		bridgeSpongeFullRounds, bridgeSpongePartialRounds)
	if err != nil {
		return nil, err
	}
	return &circuitBridgeSponge{api: api, permutation: permutation}, nil
}

func (h *circuitBridgeSponge) Write(fields ...frontend.Variable) {
	h.fields = append(h.fields, fields...)
}

func (h *circuitBridgeSponge) Sum() frontend.Variable {
	return bridgeSpongeDigest[frontend.Variable](h.fields, 0, 1, func(left, right frontend.Variable) frontend.Variable {
		return h.api.Add(left, right)
	}, h.permutation.Permutation)
}
