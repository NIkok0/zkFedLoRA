package main

import (
	"encoding/binary"
	"fmt"

	"github.com/consensys/gnark-crypto/ecc/bn254"
	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
)

const (
	linkedMagic        = "ZTL1"
	linkedPointSize    = bn254.SizeOfG1AffineCompressed
	maxMatrixProof     = 64 * 1024
	maxArithmeticProof = 4096
	linkedHeaderSize   = len(linkedMagic) + (linkedCommitmentCount+1)*linkedPointSize + (3+bridgeVectorSize)*fr.Bytes + 8
	maxLinkedBytes     = linkedHeaderSize + maxMatrixProof + maxArithmeticProof
)

func linkedFields(b *linkedBundle) []*fr.Element {
	values := []*fr.Element{&b.TraceDigest, &b.MaskDigest, &b.BlindResponse}
	for i := range b.Response {
		values = append(values, &b.Response[i])
	}
	return values
}

func (b *linkedBundle) encode() []byte {
	out := []byte(linkedMagic)
	for _, point := range b.Commitments {
		value := point.Bytes()
		out = append(out, value[:]...)
	}
	mask := b.MaskCommitment.Bytes()
	out = append(out, mask[:]...)
	for _, value := range linkedFields(b) {
		encoded := value.Bytes()
		out = append(out, encoded[:]...)
	}
	out = binary.BigEndian.AppendUint32(out, uint32(len(b.MatrixProof)))
	out = binary.BigEndian.AppendUint32(out, uint32(len(b.ArithmeticProof)))
	out = append(out, b.MatrixProof...)
	return append(out, b.ArithmeticProof...)
}

func decodeLinked(raw []byte) (linkedBundle, error) {
	b := linkedBundle{}
	if len(raw) < linkedHeaderSize || len(raw) > maxLinkedBytes || string(raw[:len(linkedMagic)]) != linkedMagic {
		return b, fmt.Errorf("invalid linked training frame")
	}
	tail := raw[len(linkedMagic):]
	decodePoint := func(point *bn254.G1Affine) bool {
		consumed, err := point.SetBytes(tail[:linkedPointSize])
		tail = tail[linkedPointSize:]
		return err == nil && consumed == linkedPointSize
	}
	for i := range b.Commitments {
		if !decodePoint(&b.Commitments[i]) {
			return b, fmt.Errorf("invalid linked tensor commitment")
		}
	}
	if !decodePoint(&b.MaskCommitment) {
		return b, fmt.Errorf("invalid linked mask commitment")
	}
	for _, value := range linkedFields(&b) {
		if err := value.SetBytesCanonical(tail[:fr.Bytes]); err != nil {
			return b, fmt.Errorf("invalid linked scalar encoding")
		}
		tail = tail[fr.Bytes:]
	}
	matrixLen, arithmeticLen := binary.BigEndian.Uint32(tail[:4]), binary.BigEndian.Uint32(tail[4:8])
	tail = tail[8:]
	if matrixLen == 0 || matrixLen > maxMatrixProof || arithmeticLen == 0 || arithmeticLen > maxArithmeticProof ||
		int(matrixLen)+int(arithmeticLen) != len(tail) {
		return b, fmt.Errorf("invalid linked proof lengths")
	}
	b.MatrixProof, b.ArithmeticProof = tail[:matrixLen], tail[matrixLen:]
	return b, nil
}
