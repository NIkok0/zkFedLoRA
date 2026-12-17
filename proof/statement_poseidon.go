package main

import (
	"fmt"

	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/std/hash/poseidon2"
)

const (
	statementBaseDomain = statementDomainBase + iota
	statementAdapterDomain
	statementInputsDomain
	statementStepDomain
)

const (
	statementLimbBytes     = 16
	statementValuesPerLimb = 7
	statementValueRadix    = uint64(1) << valueBits
	statementValueBias     = uint64(1) << (valueBits - 1)
)

func nativeStatementLimbs(data []byte) []fr.Element {
	limbs := make([]fr.Element, 0, (len(data)+statementLimbBytes-1)/statementLimbBytes)
	for start := 0; start < len(data); start += statementLimbBytes {
		var limb fr.Element
		limb.SetBytes(data[start:min(start+statementLimbBytes, len(data))])
		limbs = append(limbs, limb)
	}
	return limbs
}

func nativeStatementTensor(values []int64, rows, cols int) []fr.Element {
	if packedStatementTensors {
		fields := []fr.Element{fr.NewElement(uint64(rows)), fr.NewElement(uint64(cols))}
		radix, bias := fr.NewElement(statementValueRadix), fr.NewElement(statementValueBias)
		for start := 0; start < len(values); start += statementValuesPerLimb {
			var limb, digit fr.Element
			for _, value := range values[start:min(start+statementValuesPerLimb, len(values))] {
				digit.SetInt64(value).Add(&digit, &bias)
				limb.Mul(&limb, &radix).Add(&limb, &digit)
			}
			fields = append(fields, limb)
		}
		return fields
	}
	fields := make([]fr.Element, len(values)+2)
	fields[0], fields[1] = fr.NewElement(uint64(rows)), fr.NewElement(uint64(cols))
	for i, value := range values {
		fields[i+2].SetInt64(value)
	}
	return fields
}

func baseProjectionDigest(base []int64) [32]byte {
	if poseidonStatements {
		hash := decoderHash(append([]fr.Element{fr.NewElement(statementBaseDomain)},
			nativeStatementTensor(base, inputWidth, outputWidth)...)...)
		return hash.Bytes()
	}
	return hashNative("base-projection", encodeSignedTensor(base, inputWidth, outputWidth))
}

func projectionInputsDigest(x, g []int64, salt []byte) [32]byte {
	if poseidonStatements {
		values := append([]fr.Element{fr.NewElement(statementInputsDomain)}, nativeStatementLimbs(salt)...)
		values = append(values, nativeStatementTensor(x, batch, inputWidth)...)
		values = append(values, nativeStatementTensor(g, batch, outputWidth)...)
		hash := decoderHash(values...)
		return hash.Bytes()
	}
	return hashNative("projection-inputs", salt, encodeSignedTensor(x, batch, inputWidth),
		encodeSignedTensor(g, batch, outputWidth))
}

func poseidonStatementValues(statement []byte) ([]fr.Element, error) {
	if len(statement) != statementSize {
		return nil, fmt.Errorf("invalid statement length")
	}
	body := statement[len(statementPrefix):]
	values := append([]fr.Element{fr.NewElement(statementStepDomain)}, nativeStatementLimbs(body[:contextSize])...)
	values = append(values, nativeStatementLimbs(body[contextSize:contextSize+32])...)
	for start := contextSize + 32; start < len(body); start += fr.Bytes {
		var digest fr.Element
		if err := digest.SetBytesCanonical(body[start : start+fr.Bytes]); err != nil {
			return nil, fmt.Errorf("non-canonical Poseidon2 statement digest")
		}
		values = append(values, digest)
	}
	return values, nil
}

func circuitStatementLimbs(api frontend.API, data []frontend.Variable) []frontend.Variable {
	limbs := make([]frontend.Variable, 0, (len(data)+statementLimbBytes-1)/statementLimbBytes)
	for start := 0; start < len(data); start += statementLimbBytes {
		var limb frontend.Variable = 0
		for _, value := range data[start:min(start+statementLimbBytes, len(data))] {
			api.ToBinary(value, 8)
			limb = api.Add(api.Mul(limb, 256), value)
		}
		limbs = append(limbs, limb)
	}
	return limbs
}

func circuitStatementTensor(api frontend.API, t tensor) []frontend.Variable {
	for _, value := range t.values {
		biasedBits(api, value, valueBits)
	}
	return encodeCheckedTensor(api, t)
}

// Only call after establishing the signed range of every digit.
func encodeCheckedTensor(api frontend.API, t tensor) []frontend.Variable {
	fields := []frontend.Variable{t.rows, t.cols}
	if !packedStatementTensors {
		return append(fields, t.values...)
	}
	// The shape fixes the number of digits, including the final partial limb.
	// Seven range-checked 32-bit digits fit below the BN254 scalar modulus.
	for start := 0; start < len(t.values); start += statementValuesPerLimb {
		var limb frontend.Variable = 0
		for _, value := range t.values[start:min(start+statementValuesPerLimb, len(t.values))] {
			limb = api.Add(api.Mul(limb, statementValueRadix), api.Add(value, statementValueBias))
		}
		fields = append(fields, limb)
	}
	return fields
}

func (c *projectionCircuit) bindPoseidonStatement(api frontend.API, base, a, b, x, g, finalA, finalB tensor) error {
	hasher, err := poseidon2.New(api)
	if err != nil {
		return err
	}
	hash := func(domain int, parts ...[]frontend.Variable) frontend.Variable {
		hasher.Reset()
		hasher.Write(domain)
		for _, values := range parts {
			hasher.Write(values...)
		}
		return hasher.Sum()
	}
	var baseHash frontend.Variable
	if c.FixedBase != nil {
		digest := baseProjectionDigest(c.FixedBase)
		var value fr.Element
		if err := value.SetBytesCanonical(digest[:]); err != nil {
			return err
		}
		baseHash = value
	} else {
		baseHash = hash(statementBaseDomain, circuitStatementTensor(api, base))
	}
	startHash := hash(statementAdapterDomain, circuitStatementTensor(api, a), circuitStatementTensor(api, b))
	inputHash := hash(statementInputsDomain, circuitStatementLimbs(api, c.Salt[:]),
		circuitStatementTensor(api, x), circuitStatementTensor(api, g))
	finalHash := hash(statementAdapterDomain, circuitStatementTensor(api, finalA), circuitStatementTensor(api, finalB))
	configHash := hashNative("unit-scale-centered-sgd", configEncoding())
	configLimbs := nativeStatementLimbs(configHash[:])
	components := []frontend.Variable{configLimbs[0], configLimbs[1], baseHash, startHash, inputHash, finalHash}
	digest := hash(statementStepDomain, circuitStatementLimbs(api, c.Context[:]), components)
	api.AssertIsEqual(digest, c.StatementHash[0])
	api.AssertIsEqual(c.StatementHash[1], 0)
	return nil
}
