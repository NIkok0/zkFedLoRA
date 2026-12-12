package main

import (
	"fmt"

	"github.com/consensys/gnark/frontend"
)

const (
	bridgeWidth      = outputWidth
	bridgeVectorSize = batch * bridgeWidth
)

// The eight tensors are ordered as X, G, A, B, DeltaY, GradA, GradB, DeltaX.
var linkedTensorNames = [...]string{"X", "G", "A", "B", "DeltaY", "GradA", "GradB", "DeltaX"}

type linkedCircuit struct {
	Step        projectionCircuit
	TraceDigest frontend.Variable                   `gnark:",public"`
	MaskDigest  frontend.Variable                   `gnark:",public"`
	Rho         frontend.Variable                   `gnark:",public"`
	Challenge   frontend.Variable                   `gnark:",public"`
	Response    [bridgeVectorSize]frontend.Variable `gnark:",public"`

	TraceSalt, MaskSalt frontend.Variable
	Mask                [bridgeVectorSize]frontend.Variable
	DeltaY              [batch * outputWidth]frontend.Variable
	RawGradA            [rank * outputWidth]frontend.Variable
	RawGradB            [bridgeWidth * rank]frontend.Variable
	DeltaX              [batch * bridgeWidth]frontend.Variable
}

func padRows[T any](values []T, rows, width int, zero T) []T {
	entries := make([]T, rows*bridgeWidth)
	for i := 0; i < rows; i++ {
		copy(entries[i*bridgeWidth:i*bridgeWidth+width], values[i*width:(i+1)*width])
		for j := width; j < bridgeWidth; j++ {
			entries[i*bridgeWidth+j] = zero
		}
	}
	return entries
}

// The matrix opening protocol works on Boolean hypercubes. Pad only the
// opening vectors. The statement, SGD and packed trace keep the logical rank.
func openingRank() int {
	r := 1
	for r < rank {
		r *= 2
	}
	return r
}

func paddedFactor[T any](values []T, transpose bool, zero T) []T {
	if openingRank() == rank {
		return values
	}
	out := make([]T, bridgeWidth*openingRank())
	for i := range out {
		out[i] = zero
	}
	for i, v := range values {
		out[openingIndex(i, transpose)] = v
	}
	return out
}

func openingIndex(i int, transpose bool) int {
	if transpose {
		return i/rank*openingRank() + i%rank
	}
	return i
}

func (c *linkedCircuit) trace() [][]frontend.Variable {
	b := make([]frontend.Variable, bridgeWidth*rank)
	copy(b, c.Step.B[:])
	for i := len(c.Step.B); i < len(b); i++ {
		b[i] = 0
	}
	return [][]frontend.Variable{
		padRows(c.Step.X[:], batch, inputWidth, frontend.Variable(0)),
		c.Step.G[:], paddedFactor(c.Step.A[:], false, frontend.Variable(0)), paddedFactor(b, true, frontend.Variable(0)),
		c.DeltaY[:], paddedFactor(c.RawGradA[:], false, frontend.Variable(0)), paddedFactor(c.RawGradB[:], true, frontend.Variable(0)), c.DeltaX[:],
	}
}

func (c *linkedCircuit) raw(api frontend.API, base, _a, _b, x, g tensor) [4]tensor {
	deltaX := make([]frontend.Variable, 0, batch*inputWidth)
	for row := 0; row < batch; row++ {
		start := row * bridgeWidth
		deltaX = append(deltaX, c.DeltaX[start:start+inputWidth]...)
		for j := inputWidth; j < bridgeWidth; j++ {
			api.AssertIsEqual(c.DeltaX[start+j], 0)
		}
	}
	for i := inputWidth * rank; i < len(c.RawGradB); i++ {
		api.AssertIsEqual(c.RawGradB[i], 0)
	}
	return [4]tensor{
		mergeBase(api, mul(api, x, base), tensor{c.DeltaY[:], batch, outputWidth}),
		{c.RawGradA[:], rank, outputWidth},
		{c.RawGradB[:inputWidth*rank], inputWidth, rank},
		mergeBase(api, mul(api, g, base.transpose()), tensor{deltaX, batch, inputWidth}),
	}
}

func (c *linkedCircuit) Define(api frontend.API) error {
	var relations [4]tensor
	project := func(api frontend.API, base, a, b, x, g tensor) [4]tensor {
		relations = c.raw(api, base, a, b, x, g)
		return relations
	}
	if err := c.Step.defineStep(api, project); err != nil {
		return err
	}
	return c.bindTrace(api, relations)
}

func (c *linkedCircuit) bindTrace(api frontend.API, relations [4]tensor) error {
	if openingRank() > batch {
		return fmt.Errorf("matrix opening rank %d exceeds bridge capacity %d", openingRank(), batch)
	}
	trace := c.trace()
	traceHasher, err := newBridgeCircuitHasher(api)
	if err != nil {
		return err
	}
	traceHasher.Write(traceDomain, c.TraceSalt, len(trace)-firstTraceHashedTensor)
	if packedBridgeTrace {
		for _, relation := range relations {
			traceHasher.Write(len(relation.values))
			traceHasher.Write(circuitPackedTrace(api, relation.values)...)
		}
	}
	coefficient := frontend.Variable(1)
	var aggregate [bridgeVectorSize]frontend.Variable
	for i := range aggregate {
		aggregate[i] = 0
	}
	for tensorIndex, values := range trace {
		if !packedBridgeTrace && tensorIndex >= firstTraceHashedTensor {
			traceHasher.Write(len(values))
			traceHasher.Write(values...)
		}
		for i, value := range values {
			aggregate[i] = api.Add(aggregate[i], api.Mul(coefficient, value))
		}
		coefficient = api.Mul(coefficient, c.Rho)
	}
	api.AssertIsEqual(traceHasher.Sum(), c.TraceDigest)
	if err := checkpointConstraints(api, "trace_hash_and_batch"); err != nil {
		return err
	}
	maskHasher, err := newBridgeCircuitHasher(api)
	if err != nil {
		return err
	}
	maskHasher.Write(maskDomain, c.MaskSalt, len(c.Mask))
	maskHasher.Write(c.Mask[:]...)
	api.AssertIsEqual(maskHasher.Sum(), c.MaskDigest)
	if err := checkpointConstraints(api, "mask_hash"); err != nil {
		return err
	}
	for i, value := range aggregate {
		api.AssertIsEqual(api.Add(c.Mask[i], api.Mul(c.Challenge, value)), c.Response[i])
	}
	return checkpointConstraints(api, "bridge_response")
}
