//go:build zkfed_sequence8

package main

import (
	"slices"
	"testing"
)

func TestFixedAttentionMatchesFloatingReference(t *testing.T) {
	for length := 1; length <= batch; length++ {
		count := 1 << (2 * length)
		tokens := make([]int, length)
		for index := 0; index < count; index++ {
			for pos := range tokens {
				tokens[pos] = (index >> (2 * pos)) & (decoderVocab - 1)
			}
			got := decoderFixedAttentionRow(tokens)
			want := decoderAttentionRow(tokens)
			if !slices.Equal(got, want) {
				t.Fatalf("prefix %v: fixed attention %v, floating reference %v", tokens, got, want)
			}
		}
	}
}
