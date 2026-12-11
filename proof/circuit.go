package main

import (
	"crypto/sha256"
	"encoding/binary"
	"math/big"

	"github.com/consensys/gnark/frontend"
	circuitHash "github.com/consensys/gnark/std/hash"
	"github.com/consensys/gnark/std/hash/sha2"
	"github.com/consensys/gnark/std/math/uints"
)

const (
	fractionBits    = 16
	valueBits       = 32
	accumulatorBits = 120
	scale           = 1 << fractionBits
	learningRateQ   = 1024
	contextSize     = 88
	statementPrefix = "zkfedlora/projection-sgd/" + statementVersion + "\x00"
)

type projectionCircuit struct {
	Dense         bool                 `gnark:"-"`
	FixedBase     []int64              `gnark:"-"`
	StatementHash [2]frontend.Variable `gnark:",public"`
	Context       [contextSize]frontend.Variable
	Salt          [32]frontend.Variable
	Base          [inputWidth * outputWidth]frontend.Variable
	A             [rank * outputWidth]frontend.Variable
	B             [inputWidth * rank]frontend.Variable
	X             [batch * inputWidth]frontend.Variable
	G             [batch * outputWidth]frontend.Variable
	Y             [batch * outputWidth]frontend.Variable
	GradA         [rank * outputWidth]frontend.Variable
	GradB         [inputWidth * rank]frontend.Variable
	GradX         [batch * inputWidth]frontend.Variable
	FinalA        [rank * outputWidth]frontend.Variable
	FinalB        [inputWidth * rank]frontend.Variable
}

type tensor struct {
	values     []frontend.Variable
	rows, cols int
}

func (t tensor) at(row, col int) frontend.Variable {
	return t.values[row*t.cols+col]
}

func (t tensor) transpose() tensor {
	entries := make([]frontend.Variable, len(t.values))
	for row := 0; row < t.rows; row++ {
		for col := 0; col < t.cols; col++ {
			entries[col*t.rows+row] = t.at(row, col)
		}
	}
	return tensor{entries, t.cols, t.rows}
}

func mul(api frontend.API, a, b tensor) tensor {
	if a.cols != b.rows {
		panic("incompatible circuit tensor shapes")
	}
	entries := make([]frontend.Variable, a.rows*b.cols)
	for row := 0; row < a.rows; row++ {
		for col := 0; col < b.cols; col++ {
			var accumulator frontend.Variable = 0
			for shared := 0; shared < a.cols; shared++ {
				accumulator = api.Add(accumulator, api.Mul(a.at(row, shared), b.at(shared, col)))
			}
			entries[row*b.cols+col] = accumulator
		}
	}
	return tensor{entries, a.rows, b.cols}
}

// biasedBits proves the signed interval [-2^(width-1), 2^(width-1)).
func biasedBits(api frontend.API, value frontend.Variable, width int) []frontend.Variable {
	return api.ToBinary(api.Add(value, uint64(1)<<(width-1)), width)
}

func enforceRescale(api frontend.API, raw, quotient frontend.Variable, fraction int) {
	biasedBits(api, quotient, valueBits)
	remainder := api.Sub(raw, api.Mul(uint64(1)<<fraction, quotient))
	biasedBits(api, remainder, fraction)
}

func enforceSGD(api frontend.API, before, gradient, after []frontend.Variable) {
	for i := range before {
		enforceRescale(api, api.Mul(learningRateQ, gradient[i]), api.Sub(before[i], after[i]), fractionBits)
	}
}

func mergeBase(api frontend.API, frozen, adapter tensor) tensor {
	for i := range frozen.values {
		frozen.values[i] = api.Add(api.Mul(scale, frozen.values[i]), adapter.values[i])
	}
	return frozen
}

func (c *projectionCircuit) projection(api frontend.API, base, a, b, x, g tensor) [4]tensor {
	if c.Dense {
		weight := mergeBase(api, tensor{append([]frontend.Variable(nil), base.values...), base.rows, base.cols},
			mul(api, b, a))
		gradWeight := mul(api, x.transpose(), g)
		return [4]tensor{
			mul(api, x, weight), mul(api, b.transpose(), gradWeight),
			mul(api, gradWeight, a.transpose()), mul(api, g, weight.transpose()),
		}
	}
	u := mul(api, x, b)
	v := mul(api, g, a.transpose())
	return [4]tensor{
		mergeBase(api, mul(api, x, base), mul(api, u, a)),
		mul(api, u.transpose(), g), mul(api, x.transpose(), v),
		mergeBase(api, mul(api, g, base.transpose()), mul(api, v, b.transpose())),
	}
}

func (c *projectionCircuit) Define(api frontend.API) error {
	return c.defineStep(api, c.projection)
}

func (c *projectionCircuit) defineStep(api frontend.API, project func(frontend.API, tensor, tensor, tensor, tensor, tensor) [4]tensor) error {
	var bytesAPI *uints.Bytes
	var hashers []circuitHash.BinaryFixedLengthHasher
	if !poseidonStatements {
		var err error
		bytesAPI, err = uints.NewBytes(api)
		if err != nil {
			return err
		}
		hashers = make([]circuitHash.BinaryFixedLengthHasher, 5)
		for i := range hashers {
			hashers[i], err = sha2.New(api)
			if err != nil {
				return err
			}
		}
	}
	hash := func(domain string, parts ...[]uints.U8) []uints.U8 {
		hasher := hashers[0]
		hashers = hashers[1:]
		hasher.Write(uints.NewU8Array(hashPrefix(domain)))
		for _, part := range parts {
			hasher.Write(uints.NewU8Array(lengthBytes(len(part))))
			hasher.Write(part)
		}
		return hasher.Sum()
	}

	base := tensor{c.Base[:], inputWidth, outputWidth}
	if c.FixedBase != nil {
		if err := validateFixedBase(c.FixedBase); err != nil {
			return err
		}
		for i, value := range c.FixedBase {
			api.AssertIsEqual(base.values[i], value)
		}
		base = constantTensor(c.FixedBase, inputWidth, outputWidth)
	}
	a := tensor{c.A[:], rank, outputWidth}
	b := tensor{c.B[:], inputWidth, rank}
	x := tensor{c.X[:], batch, inputWidth}
	g := tensor{c.G[:], batch, outputWidth}
	finalA := tensor{c.FinalA[:], rank, outputWidth}
	finalB := tensor{c.FinalB[:], inputWidth, rank}

	// Statement tensor encoding proves the external entries are signed 32-bit.
	// Widths up to 64, rank at most two, and batch at most eight give up to
	// 512 signed triple-product terms per entry, plus the scaled frozen term.
	// Their absolute values sum to less than 2^103,
	// so the field operations implement signed integers without modular aliasing.
	quotients := [4][]frontend.Variable{c.Y[:], c.GradA[:], c.GradB[:], c.GradX[:]}
	relations := project(api, base, a, b, x, g)
	if err := checkpointConstraints(api, "projection_products"); err != nil {
		return err
	}
	for index, relation := range relations {
		for i, value := range relation.values {
			enforceRescale(api, value, quotients[index][i], 2*fractionBits)
		}
	}
	enforceSGD(api, a.values, c.GradA[:], finalA.values)
	enforceSGD(api, b.values, c.GradB[:], finalB.values)
	if err := checkpointConstraints(api, "q16_rescale_and_sgd"); err != nil {
		return err
	}
	if poseidonStatements {
		if err := c.bindPoseidonStatement(api, base, a, b, x, g, finalA, finalB); err != nil {
			return err
		}
		return checkpointConstraints(api, "statement_hash_and_encoding")
	}

	configHash := hashNative("unit-scale-centered-sgd", configEncoding())
	var baseHash []uints.U8
	if c.FixedBase != nil {
		digest := baseProjectionDigest(c.FixedBase)
		baseHash = uints.NewU8Array(digest[:])
	} else {
		baseHash = hash("base-projection", encodeTensor(api, bytesAPI, base))
	}
	startHash := hash("adapter", encodeTensor(api, bytesAPI, a), encodeTensor(api, bytesAPI, b))
	inputHash := hash("projection-inputs", asBytes(bytesAPI, c.Salt[:]),
		encodeTensor(api, bytesAPI, x), encodeTensor(api, bytesAPI, g))
	finalHash := hash("adapter", encodeTensor(api, bytesAPI, finalA), encodeTensor(api, bytesAPI, finalB))
	statement := uints.NewU8Array([]byte(statementPrefix))
	for _, part := range [][]uints.U8{
		asBytes(bytesAPI, c.Context[:]), uints.NewU8Array(configHash[:]),
		baseHash, startHash, inputHash, finalHash,
	} {
		statement = append(statement, part...)
	}
	digest := hash("step-statement", statement)
	for i, expected := range c.StatementHash {
		var packed frontend.Variable = 0
		for _, value := range digest[i*16 : (i+1)*16] {
			packed = api.Add(api.Mul(packed, 256), bytesAPI.Value(value))
		}
		api.AssertIsEqual(packed, expected)
	}
	return checkpointConstraints(api, "statement_hash_and_encoding")
}

func encodeTensor(api frontend.API, bytesAPI *uints.Bytes, t tensor) []uints.U8 {
	encoded := append(uints.NewU8Array(lengthBytes(t.rows)), uints.NewU8Array(lengthBytes(t.cols))...)
	for _, value := range t.values {
		bits := biasedBits(api, value, valueBits)
		sign := api.Sub(1, bits[valueBits-1])
		bits[valueBits-1] = sign
		for byteIndex := 0; byteIndex < valueBits/8; byteIndex++ {
			start := 8 * byteIndex
			encoded = append(encoded, bytesAPI.ValueOf(api.FromBinary(bits[start:start+8]...)))
		}
		extension := bytesAPI.ValueOf(api.Mul(255, sign))
		for byteIndex := valueBits / 8; byteIndex < 8; byteIndex++ {
			encoded = append(encoded, extension)
		}
	}
	return encoded
}

func asBytes(bytesAPI *uints.Bytes, values []frontend.Variable) []uints.U8 {
	result := make([]uints.U8, len(values))
	for i, value := range values {
		result[i] = bytesAPI.ValueOf(value)
	}
	return result
}

func lengthBytes(size int) []byte {
	return binary.LittleEndian.AppendUint64(nil, uint64(size))
}

func configEncoding() []byte {
	encoded := binary.LittleEndian.AppendUint64([]byte{fractionBits, valueBits, accumulatorBits}, learningRateQ)
	// The original widths keep their existing statement encodings.
	wide := inputWidth != 3 || outputWidth != 4
	if rank != 1 || wide {
		encoded = binary.LittleEndian.AppendUint64(encoded, rank)
	}
	if wide {
		encoded = binary.LittleEndian.AppendUint64(encoded, inputWidth)
		encoded = binary.LittleEndian.AppendUint64(encoded, outputWidth)
	}
	if poseidonStatements {
		encoded = append(encoded, statementVersion...)
	}
	if batch != 2 {
		encoded = binary.LittleEndian.AppendUint64(encoded, batch)
	}
	return encoded
}

func hashPrefix(domain string) []byte {
	return []byte("zkfedlora/" + domain + "/v1\x00")
}

func hashNative(domain string, parts ...[]byte) [32]byte {
	hash := sha256.New()
	hash.Write(hashPrefix(domain))
	for _, part := range parts {
		hash.Write(lengthBytes(len(part)))
		hash.Write(part)
	}
	var result [32]byte
	copy(result[:], hash.Sum(nil))
	return result
}

func publicAssignment(statement []byte) (projectionCircuit, error) {
	if poseidonStatements {
		values, err := poseidonStatementValues(statement)
		if err != nil {
			return projectionCircuit{}, err
		}
		return projectionCircuit{StatementHash: [2]frontend.Variable{decoderHash(values...), 0}}, nil
	}
	digest := hashNative("step-statement", statement)
	return projectionCircuit{StatementHash: [2]frontend.Variable{
		new(big.Int).SetBytes(digest[:16]), new(big.Int).SetBytes(digest[16:]),
	}}, nil
}
