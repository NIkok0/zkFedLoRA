//go:build (zkfed_width16 || zkfed_width32 || zkfed_width64) && (zkfed_rank2 || zkfed_rank4 || zkfed_rank8) && zkfed_packed_statement

package main

import "math/rand"

// Small signed inputs keep the independent dense oracle within int64.
func clientScaleInput(count, trial int) ([]roundAdapter, roundAdapter, int64) {
	rng := rand.New(rand.NewSource(20261214 + int64(trial)))
	makeAdapter := func() roundAdapter {
		a := roundAdapter{make([]int64, rank*outputWidth), make([]int64, inputWidth*rank)}
		for _, v := range [][]int64{a.A, a.B} {
			for i := range v {
				v[i] = rng.Int63n(257) - 128
			}
		}
		return a
	}
	target := makeAdapter()
	clients := make([]roundAdapter, count)
	for i := range clients {
		clients[i] = makeAdapter()
	}
	var sse int64
	for i := 0; i < inputWidth; i++ {
		for j := 0; j < outputWidth; j++ {
			var entry int64
			for _, c := range clients {
				for k := 0; k < rank; k++ {
					entry += c.B[i*rank+k]*c.A[k*outputWidth+j] - target.B[i*rank+k]*target.A[k*outputWidth+j]
				}
			}
			sse += entry * entry
		}
	}
	return clients, target, sse
}
