package main

import (
	"math"
	"testing"

	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
)

func TestDecoderAttentionTable(t *testing.T) {
	for i, row := range decoderAttention {
		for j, weight := range row {
			q0 := float64(tokenEmbedding(j, 1, 0)) / scale
			q1 := float64(tokenEmbedding(j, 1, 1)) / scale
			k0 := float64(tokenEmbedding(i, 0, 0)) / scale
			k1 := float64(tokenEmbedding(i, 0, 1)) / scale
			difference := (q0*(q0-k0) + q1*(q1-k1)) / math.Sqrt2
			expected := int64(math.Round(scale / (1 + math.Exp(difference))))
			if weight != expected {
				t.Fatalf("attention[%d,%d] = %d; expected %d", i, j, weight, expected)
			}
		}
	}
}

func TestDecoderEnrollmentSlots(t *testing.T) {
	corpus := extendDecoderCorpus([decoderSlots][3]int{{0, 1, 2}, {1, 2, 3}, {2, 0, 1}, {3, 1, 0}})
	for slot := range corpus {
		root, m, err := registerDecoder(corpus, slot)
		if err != nil {
			t.Fatal(err)
		}
		salt, err := decodeField(m.Salt)
		if err != nil {
			t.Fatal(err)
		}
		fold := func(current fr.Element) fr.Element {
			for level, encoded := range m.Siblings {
				sibling, err := decodeField(encoded)
				if err != nil {
					t.Fatal(err)
				}
				if (slot>>level)&1 == 1 {
					current = decoderParent(sibling, current, level)
				} else {
					current = decoderParent(current, sibling, level)
				}
			}
			return current
		}
		value := fold(decoderLeaf(slot, m.Tokens, salt))
		if !root.Equal(&value) {
			t.Fatalf("incorrect proof for slot %d", slot)
		}
		last := decoderTokens - 1
		m.Tokens[last] = (m.Tokens[last] + 1) % decoderVocab
		value = fold(decoderLeaf(slot, m.Tokens, salt))
		if root.Equal(&value) {
			t.Fatalf("changed target token matched the root at slot %d", slot)
		}
	}
}
