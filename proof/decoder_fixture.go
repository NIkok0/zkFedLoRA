package main

import (
	"bytes"
	"crypto/rand"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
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

func encodeFixtureTensor(values []int64, rows, cols int) []byte {
	result := append(lengthBytes(rows), lengthBytes(cols)...)
	for _, value := range values {
		result = binary.LittleEndian.AppendUint64(result, uint64(value))
	}
	return result
}

func encodeFixtureStep(context []byte, input privateInputs, salt []byte) []byte {
	config := hashNative("unit-scale-centered-sgd", configEncoding())
	base := hashNative("base-projection", encodeFixtureTensor(input.Base, inputWidth, outputWidth))
	start := hashNative("adapter", encodeFixtureTensor(input.A, rank, outputWidth), encodeFixtureTensor(input.B, inputWidth, rank))
	projection := hashNative("projection-inputs", salt, encodeFixtureTensor(input.X, batch, inputWidth), encodeFixtureTensor(input.G, batch, outputWidth))
	final := hashNative("adapter", encodeFixtureTensor(input.FinalA, rank, outputWidth), encodeFixtureTensor(input.FinalB, inputWidth, rank))
	result := append([]byte(statementPrefix), context...)
	for _, value := range [5][32]byte{config, base, start, projection, final} {
		result = append(result, value[:]...)
	}
	return result
}

func deriveDecoderFixture(tokens []int) (privateInputs, error) {
	input := privateInputs{
		Base: []int64{28000, -5000, 31000, 1200, 12000, 1500, -19000, 8000, 18000, 2000, 4000, -10000},
		A:    []int64{27000, 20000, -19000, 8000}, B: []int64{16000, -21000, 27000},
		X: decoderInput(tokens),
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

func decoderFixture(directory string) error {
	corpus := [decoderSlots][decoderTokens]int{{0, 1, 2}, {1, 2, 3}, {2, 0, 1}, {3, 1, 0}}
	const slot = 2
	root, membership, err := registerDecoder(corpus, slot)
	if err != nil {
		return err
	}
	input, err := deriveDecoderFixture(membership.Tokens)
	if err != nil {
		return err
	}
	var inputSalt [32]byte
	if _, err := rand.Read(inputSalt[:]); err != nil {
		return err
	}
	input.Salt = hex.EncodeToString(inputSalt[:])
	run := hashNative("decoder-fixture-run", []byte("small-decoder"))
	parent := hashNative("decoder-fixture-parent", []byte("round-zero"))
	context := append([]byte(nil), run[:]...)
	for _, id := range []uint64{1, 7, 0} {
		context = binary.LittleEndian.AppendUint64(context, id)
	}
	context = append(context, parent[:]...)
	statement := decoderStatement{Step: encodeFixtureStep(context, input, inputSalt[:]), Root: root, Slot: slot}
	witnessJSON, err := json.Marshal(input)
	if err != nil {
		return err
	}
	membershipJSON, err := json.Marshal(membership)
	if err != nil {
		return err
	}
	if err := os.Mkdir(directory, 0700); err != nil {
		return err
	}
	for _, file := range []struct {
		name     string
		contents []byte
	}{
		{"statement.bin", statement.bytes()}, {"plan.bin", statement.plan()},
		{"witness.json", witnessJSON}, {"membership.json", membershipJSON},
	} {
		if err := save(filepath.Join(directory, file.name), bytes.NewReader(file.contents)); err != nil {
			return err
		}
	}
	return nil
}
