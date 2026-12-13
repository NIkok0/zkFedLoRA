package opening

import (
	"github.com/consensys/gnark-crypto/ecc/bn254"
	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
)

const (
	privateMagic        = "ZMG1"
	compressedPointSize = bn254.SizeOfG1AffineCompressed
)

func relationBytes(rounds int) int {
	return 5*compressedPointSize + 3*fr.Bytes + rounds*(6*compressedPointSize+7*fr.Bytes)
}

func appendPoints(frame []byte, values ...point) []byte {
	for _, value := range values {
		encoded := value.Bytes()
		frame = append(frame, encoded[:]...)
	}
	return frame
}

func appendScalars(frame []byte, values ...scalar) []byte {
	for _, value := range values {
		encoded := value.Bytes()
		frame = append(frame, encoded[:]...)
	}
	return frame
}

func appendRelation(frame []byte, proof privateRelation) []byte {
	frame = appendPoints(frame, proof.output)
	for _, round := range proof.rounds {
		frame = appendPrivateRound(frame, round)
	}
	frame = appendPoints(frame, proof.left, proof.right)
	frame = appendPoints(frame, proof.product.masks[:]...)
	return appendScalars(frame, proof.product.responses[:]...)
}

type relationReader struct {
	encoded []byte
	offset  int
}

func (r *relationReader) take(length int) []byte {
	if length > len(r.encoded)-r.offset {
		return nil
	}
	start := r.offset
	r.offset += length
	return r.encoded[start:r.offset]
}

func (r *relationReader) point(dest *point) bool {
	data := r.take(compressedPointSize)
	if data == nil {
		return false
	}
	n, err := dest.SetBytes(data)
	return err == nil && n == compressedPointSize
}

func (r *relationReader) scalar(dest *scalar) bool {
	data := r.take(fr.Bytes)
	return data != nil && dest.SetBytesCanonical(data) == nil
}

func (r *relationReader) points(values []point) bool {
	for i := range values {
		if !r.point(&values[i]) {
			return false
		}
	}
	return true
}

func (r *relationReader) scalars(values []scalar) bool {
	for i := range values {
		if !r.scalar(&values[i]) {
			return false
		}
	}
	return true
}

func (r *relationReader) readRelation(rounds int) (privateRelation, bool) {
	data := r.take(relationBytes(rounds))
	if data == nil {
		return privateRelation{}, false
	}
	wire := relationReader{encoded: data}
	proof := privateRelation{rounds: make([]privateRound, rounds)}
	if !wire.point(&proof.output) {
		return privateRelation{}, false
	}
	for i := range proof.rounds {
		message := &proof.rounds[i]
		if !wire.readRound(message) {
			return privateRelation{}, false
		}
	}
	if !wire.point(&proof.left) || !wire.point(&proof.right) ||
		!wire.points(proof.product.masks[:]) || !wire.scalars(proof.product.responses[:]) {
		return privateRelation{}, false
	}
	return proof, wire.offset == len(data)
}

func appendPrivateRound(frame []byte, round privateRound) []byte {
	frame = appendPoints(frame, round.coefficients[:]...)
	frame = appendScalars(frame, round.blindDifference)
	frame = appendPoints(frame, round.masks[:]...)
	frame = appendScalars(frame, round.values[:]...)
	frame = appendScalars(frame, round.blinds[:]...)
	return frame
}

func (wire *relationReader) readRound(message *privateRound) bool {
	return wire.points(message.coefficients[:]) && wire.scalar(&message.blindDifference) &&
		wire.points(message.masks[:]) && wire.scalars(message.values[:]) && wire.scalars(message.blinds[:])
}
