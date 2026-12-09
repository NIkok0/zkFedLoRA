package opening

import (
	"bytes"
	"math/bits"
	"testing"

	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
)

func TestPrivateMatrixRoundTrip(t *testing.T) {
	for _, layout := range [][3]int{{1, 1, 1}, {2, 4, 2}, {4, 2, 1}} {
		for _, dense := range []bool{false, true} {
			for _, batch := range []bool{false, true} {
				config := MatrixConfig{layout[0], layout[1], layout[2], dense, batch}
				prover, err := NewMatrixProofSystem(config)
				if err != nil {
					t.Fatal(err)
				}
				statement, proof, err := prover.Prove([32]byte{99}, privateFixture(layout[0], layout[1], layout[2]))
				if err != nil {
					t.Fatal(err)
				}
				verifier, err := NewMatrixProofSystem(config)
				if err != nil {
					t.Fatal(err)
				}
				if !verifier.Verify(statement, proof) {
					t.Fatalf("independent verification failed for %+v", config)
				}
			}
		}
	}
}

func TestPrivateMatrixRejectsTampering(t *testing.T) {
	config := MatrixConfig{2, 4, 1, false, true}
	p, err := NewMatrixProofSystem(config)
	if err != nil {
		t.Fatal(err)
	}
	inputs := privateFixture(config.Tokens, config.Width, config.Rank)
	statement, proof, err := p.Prove([32]byte{71}, inputs)
	if err != nil || !p.Verify(statement, proof) {
		t.Fatalf("original statement failed: %v", err)
	}
	altered := statement
	altered.Context[0] ^= 1
	if p.Verify(altered, proof) {
		t.Fatal("accepted a different application context")
	}
	altered = statement
	altered.TensorCommitments = append([]point(nil), statement.TensorCommitments...)
	altered.TensorCommitments[4] = addPoint(altered.TensorCommitments[4], p.parameters.basis.q)
	if p.Verify(altered, proof) {
		t.Fatal("accepted a different shared tensor commitment")
	}
	config.BatchOpenings = false
	perPoint, err := NewMatrixProofSystem(config)
	if err != nil {
		t.Fatal(err)
	}
	if perPoint.Verify(statement, proof) {
		t.Fatal("accepted a different opening policy")
	}
	one := fr.One()
	addScalar := func(original []byte, offset int) []byte {
		modified := bytes.Clone(original)
		var parsed scalar
		if err := parsed.SetBytesCanonical(modified[offset : offset+fr.Bytes]); err != nil {
			t.Fatal(err)
		}
		parsed.Add(&parsed, &one)
		encoded := parsed.Bytes()
		copy(modified[offset:], encoded[:])
		return modified
	}
	firstRounds := bits.Len(uint(p.g.dim(p.g.relations[0].left).cols)) - 1
	firstRelationEnd := len(privateMagic) + relationBytes(firstRounds)
	changeBlindDifference := len(privateMagic) + 4*compressedPointSize
	firstPoKResponse := changeBlindDifference + fr.Bytes + 3*compressedPointSize
	for _, caseData := range []struct {
		name  string
		proof []byte
	}{
		{"truncated", proof[:len(proof)-1]},
		{"trailing", append(bytes.Clone(proof), 0)},
		{"round identity", addScalar(proof, changeBlindDifference)},
		{"round knowledge", addScalar(proof, firstPoKResponse)},
		{"terminal multiplication", addScalar(proof, firstRelationEnd-fr.Bytes)},
		{"tensor opening", addScalar(proof, len(proof)-fr.Bytes)},
	} {
		t.Run(caseData.name, func(t *testing.T) {
			if p.Verify(statement, caseData.proof) {
				t.Fatal("accepted altered proof")
			}
		})
	}
	fresh, freshProof, err := p.Prove(statement.Context, inputs)
	if err != nil || bytes.Equal(proof, freshProof) || !p.Verify(fresh, freshProof) {
		t.Fatalf("fresh randomized proof failed: %v", err)
	}
	if p.Verify(fresh, proof) {
		t.Fatal("accepted proof under fresh tensor commitments")
	}
}

func TestPrivateMatrixRejectsInconsistentWitness(t *testing.T) {
	config := MatrixConfig{2, 4, 1, false, true}
	p, err := NewMatrixProofSystem(config)
	if err != nil {
		t.Fatal(err)
	}
	inputs := privateFixture(config.Tokens, config.Width, config.Rank)
	witness, err := p.witness(inputs)
	if err != nil {
		t.Fatal(err)
	}
	u := witness["U"].data
	one := fr.One()
	u[0].Add(&u[0], &one)
	statement, blinds, err := p.commit([32]byte{37}, witness)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := p.prove(statement, witness, blinds); err == nil {
		t.Fatal("accepted a committed intermediate that disagrees with its producer")
	}
	inputs.A = inputs.A[:1]
	if _, _, err := p.Prove([32]byte{}, inputs); err == nil {
		t.Fatal("accepted malformed projection inputs")
	}
}
