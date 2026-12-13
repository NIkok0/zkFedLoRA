package main

import (
	"bytes"
	"fmt"
	"math/bits"

	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	"github.com/consensys/gnark/backend/groth16"
	"zkfedlora/proof/opening"
)

// ZBC1 reuses the canonical linked header up to the two digests. It
// replaces the blind and vector response with a fixed-length MLE opening.
const compactMagic = "ZBC1"
const responseOffset = len(linkedMagic) + (linkedCommitmentCount+1)*linkedPointSize + 2*fr.Bytes
const responseEnd = linkedHeaderSize - 8

func compactSize() int {
	rounds := bits.Len(uint(bridgeVectorSize)) - 1
	return fr.Bytes + 4 + (2+2*rounds)*linkedPointSize + 4*fr.Bytes
}

func (b *linkedBundle) encodeCompact(response []byte) ([]byte, error) {
	if len(response) != compactSize() {
		return nil, fmt.Errorf("bad compact response size")
	}
	raw := b.encode()
	out := append([]byte(compactMagic), raw[len(linkedMagic):responseOffset]...)
	out = append(out, response...)
	return append(out, raw[responseEnd:]...), nil
}

func decodeCompact(raw []byte) (linkedBundle, []byte, error) {
	end := responseOffset + compactSize()
	if len(raw) < end+8 || len(raw) > end+8+maxMatrixProof+maxArithmeticProof || !bytes.HasPrefix(raw, []byte(compactMagic)) {
		return linkedBundle{}, nil, fmt.Errorf("invalid compact frame")
	}
	// Reuse the canonical point, field and section-length checks. The
	// placeholders are never used as openings by verifyCompact.
	frame := make([]byte, responseEnd, responseEnd+len(raw)-end)
	copy(frame, linkedMagic)
	copy(frame[len(linkedMagic):], raw[len(compactMagic):responseOffset])
	b, err := decodeLinked(append(frame, raw[end:]...))
	return b, raw[responseOffset:end], err
}

func checkCompactProjection(vk groth16.VerifyingKey, statement, raw []byte, p linkedVerificationParameters) error {
	if err := validateStatement(statement); err != nil {
		return err
	}
	b, response, err := decodeCompact(raw)
	if err != nil {
		return err
	}
	if !p.matrix.Verify(opening.MatrixStatement{Context: matrixStepContext(statement), TensorCommitments: b.Commitments[:]}, b.MatrixProof) {
		return fmt.Errorf("bad matrix proof")
	}
	c, err := b.verifyCompact(statement, p, response)
	if err != nil {
		return err
	}
	c.Step, err = publicAssignment(statement)
	if err != nil {
		return err
	}
	return verifyGroth16WithKey(vk, c, b.ArithmeticProof)
}
