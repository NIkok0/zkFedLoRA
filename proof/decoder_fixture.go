package main

import (
	"bytes"
	"crypto/rand"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"

	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
)

// The fixture operands are small Q16 values. These exact int64 products stay
// below 2^63 through the largest triple product in this fixture.
func fixtureMultiply(a, b []int64, rows, shared, cols int) []int64 {
	result := make([]int64, rows*cols)
	for i := 0; i < rows; i++ {
		for j := 0; j < cols; j++ {
			for k := 0; k < shared; k++ {
				result[i*cols+j] += a[i*shared+k] * b[k*cols+j]
			}
		}
	}
	return result
}

func fixtureTranspose(a []int64, rows, cols int) []int64 {
	out := make([]int64, len(a))
	for i := 0; i < rows; i++ {
		for j := 0; j < cols; j++ {
			out[j*rows+i] = a[i*cols+j]
		}
	}
	return out
}

func fixtureRound(v int64, shift uint) int64 {
	return (v + (1 << (shift - 1))) >> shift
}

func fixtureScaledAdd(base, adapter []int64) []int64 {
	out := make([]int64, len(base))
	for i, v := range base {
		out[i] = fixtureRound(v*scale+adapter[i], 2*fractionBits)
	}
	return out
}

func fixtureGradient(raw []int64) []int64 {
	out := make([]int64, len(raw))
	for i, v := range raw {
		out[i] = fixtureRound(v, 2*fractionBits)
	}
	return out
}

func fixtureUpdate(weights, gradient []int64) []int64 {
	out := make([]int64, len(weights))
	for i, v := range weights {
		out[i] = v - fixtureRound(learningRateQ*gradient[i], fractionBits)
	}
	return out
}

func encodeSignedTensor(values []int64, rows, cols int) []byte {
	result := append(lengthBytes(rows), lengthBytes(cols)...)
	for _, value := range values {
		result = binary.LittleEndian.AppendUint64(result, uint64(value))
	}
	return result
}

func encodeFixtureStep(context []byte, input privateInputs, salt []byte) []byte {
	config := hashNative("unit-scale-centered-sgd", configEncoding())
	base := baseProjectionDigest(input.Base)
	start := (roundAdapter{input.A, input.B}).digest()
	projection := projectionInputsDigest(input.X, input.G, salt)
	final := (roundAdapter{input.FinalA, input.FinalB}).digest()
	result := append([]byte(statementPrefix), context...)
	for _, value := range [5][32]byte{config, base, start, projection, final} {
		result = append(result, value[:]...)
	}
	return result
}

func demoBase() []int64 {
	return widenWeights([]int64{28000, -5000, 31000, 1200, 12000, 1500, -19000, 8000, 18000, 2000, 4000, -10000},
		4, inputWidth, outputWidth, 7)
}

func demoInitialAdapter() roundAdapter {
	if rank == 2 {
		return roundAdapter{
			A: widenWeights([]int64{27000, 20000, -19000, 8000, -6200, 4200, 2100, 3700}, 4, rank, outputWidth, 8),
			B: widenWeights([]int64{16000, -4400, -21000, 8200, 27000, 5100}, rank, inputWidth, rank, 9),
		}
	}
	return roundAdapter{
		A: widenWeights([]int64{27000, 20000, -19000, 8000}, 4, rank, outputWidth, 8),
		B: widenWeights([]int64{16000, -21000, 27000}, rank, inputWidth, rank, 9),
	}
}

func deriveDecoderFixture(tokens []int, base []int64, initial roundAdapter) (privateInputs, error) {
	input := privateInputs{
		Base: base,
		A:    initial.A, B: initial.B,
		X: decoderInput(tokens),
	}
	if len(base) != inputWidth*outputWidth || !initial.valid() {
		return input, fmt.Errorf("invalid decoder fixture model shape")
	}
	for _, values := range [][]int64{base, initial.A, initial.B} {
		for _, value := range values {
			if value < -4*scale || value > 4*scale {
				return input, fmt.Errorf("decoder fixture model exceeds its bounded int64 arithmetic")
			}
		}
	}
	u := fixtureMultiply(input.X, input.B, batch, inputWidth, rank)
	input.Y = fixtureScaledAdd(fixtureMultiply(input.X, input.Base, batch, inputWidth, outputWidth),
		fixtureMultiply(u, input.A, batch, rank, outputWidth))
	y := constantTensor(input.Y, batch, outputWidth)
	g, _, err := decoderReference(tokens, y.values)
	if err != nil {
		return input, err
	}
	input.G = make([]int64, len(g))
	for i, value := range g {
		input.G[i] = value.(int64)
	}
	v := fixtureMultiply(input.G, fixtureTranspose(input.A, rank, outputWidth), batch, outputWidth, rank)
	input.GradA = fixtureGradient(fixtureMultiply(fixtureTranspose(u, batch, rank), input.G, rank, batch, outputWidth))
	input.GradB = fixtureGradient(fixtureMultiply(fixtureTranspose(input.X, batch, inputWidth), v, inputWidth, batch, rank))
	input.GradX = fixtureScaledAdd(fixtureMultiply(input.G, fixtureTranspose(input.Base, inputWidth, outputWidth), batch, outputWidth, inputWidth),
		fixtureMultiply(v, fixtureTranspose(input.B, inputWidth, rank), batch, rank, inputWidth))
	input.FinalA, input.FinalB = fixtureUpdate(input.A, input.GradA), fixtureUpdate(input.B, input.GradB)
	return input, nil
}

func extendDecoderCorpus(windows [decoderSlots][3]int) [decoderSlots][decoderTokens]int {
	var corpus [decoderSlots][decoderTokens]int
	for slot, window := range windows {
		copy(corpus[slot][:], window[:])
		for pos := len(window); pos < decoderTokens; pos++ {
			corpus[slot][pos] = (window[0] + slot + pos) % decoderVocab
		}
	}
	return corpus
}

func decoderFixture(directory string) error {
	corpus := extendDecoderCorpus([decoderSlots][3]int{{0, 1, 2}, {1, 2, 3}, {2, 0, 1}, {3, 1, 0}})
	const slot = 2
	run := hashNative("decoder-fixture-run", []byte("small-decoder"))
	parent := hashNative("decoder-fixture-parent", []byte("round-zero"))
	context := roundStepContext(run, parent, 1, 7)
	if _, err := writeDecoderFixture(directory, corpus, slot, context); err != nil {
		return err
	}
	model := map[string]any{
		"input_width": inputWidth, "output_width": outputWidth, "hidden_width": decoderHidden, "vocab": decoderVocab,
		"embeddings": decoderEmbeddings, "position": decoderPosition, "output_projection": decoderOutput,
		"up": decoderUp, "down": decoderDown, "head": decoderHead,
	}
	if batch == 8 {
		model["attention_exp_fraction_bits"] = decoderExpFractionBits
	}
	return saveFixtureJSON(filepath.Join(directory, "model.json"), model)
}

type decoderFixtureArtifacts struct {
	statement decoderStatement
	input     privateInputs
}

func writeDecoderFixture(directory string, corpus [decoderSlots][decoderTokens]int, slot int, context []byte) (decoderFixtureArtifacts, error) {
	root, membership, err := registerDecoder(corpus, slot)
	if err != nil {
		return decoderFixtureArtifacts{}, err
	}
	return writeDecoderStepFixture(directory, root, membership, slot, context, demoBase(), demoInitialAdapter())
}

func writeDecoderStepFixture(directory string, root fr.Element, membership decoderMembership, slot int, context []byte,
	base []int64, initial roundAdapter,
) (decoderFixtureArtifacts, error) {
	var result decoderFixtureArtifacts
	input, err := deriveDecoderFixture(membership.Tokens, base, initial)
	if err != nil {
		return result, err
	}
	var inputSalt [32]byte
	if _, err := rand.Read(inputSalt[:]); err != nil {
		return result, err
	}
	input.Salt = hex.EncodeToString(inputSalt[:])
	statement := decoderStatement{Step: encodeFixtureStep(context, input, inputSalt[:]), Root: root, Slot: uint8(slot)}
	witnessJSON, err := json.Marshal(input)
	if err != nil {
		return result, err
	}
	membershipJSON, err := json.Marshal(membership)
	if err != nil {
		return result, err
	}
	if err := os.Mkdir(directory, 0700); err != nil {
		return result, err
	}
	for _, file := range []struct {
		name     string
		contents []byte
	}{
		{"statement.bin", statement.bytes()}, {"plan.bin", statement.plan()},
		{"witness.json", witnessJSON}, {"membership.json", membershipJSON},
	} {
		if err := save(filepath.Join(directory, file.name), bytes.NewReader(file.contents)); err != nil {
			return result, err
		}
	}
	return decoderFixtureArtifacts{statement, input}, nil
}
