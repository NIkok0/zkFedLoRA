package opening

import (
	"bytes"
	"math/bits"
	"testing"

	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
)

func hiddenFixture(t *testing.T, size, count int) (HiddenParameters, HiddenStatement, HiddenWitness) {
	t.Helper()
	parameters, err := NewHiddenParameters(size)
	if err != nil {
		t.Fatal(err)
	}
	context := newTranscript("hidden-test")
	values := context.coordinates("values", size)
	statement := HiddenStatement{Context: context}
	witness := HiddenWitness{Values: values}
	statement.Tensor, witness.TensorBlind, err = parameters.CommitVector(values)
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < count; i++ {
		at := context.coordinates("query", bits.Len(uint(size))-1)
		commitment, blind, err := parameters.CommitEvaluation(inner(values, weights(at)))
		if err != nil {
			t.Fatal(err)
		}
		statement.Claims = append(statement.Claims, HiddenClaim{at, commitment})
		witness.EvaluationBlinds = append(witness.EvaluationBlinds, blind)
	}
	return parameters, statement, witness
}

func TestHiddenOpeningRoundTrip(t *testing.T) {
	for _, shape := range [][2]int{{1, 1}, {2, 3}, {16, 1}, {32, 3}} {
		p, statement, witness := hiddenFixture(t, shape[0], shape[1])
		proof, err := p.Prove(statement, witness)
		if err != nil {
			t.Fatal(err)
		}
		other, err := NewHiddenParameters(shape[0])
		if err != nil {
			t.Fatal(err)
		}
		if !other.Verify(statement, proof) {
			t.Fatalf("fresh verifier rejected %v", shape)
		}
		second, err := p.Prove(statement, witness)
		if err != nil || bytes.Equal(proof, second) || !other.Verify(statement, second) {
			t.Fatalf("expected a fresh randomized proof: %v", err)
		}
	}
}

func TestHiddenOpeningBindsPublicStatement(t *testing.T) {
	p, s, witness := hiddenFixture(t, 16, 3)
	proof, err := p.Prove(s, witness)
	if err != nil || !p.Verify(s, proof) {
		t.Fatalf("failed to prove original statement: %v", err)
	}
	for _, test := range []struct {
		name   string
		change func(*HiddenStatement)
	}{
		{"context", func(s *HiddenStatement) { s.Context[0] ^= 1 }},
		{"tensor", func(s *HiddenStatement) { s.Tensor = addPoint(s.Tensor, p.basis.q) }},
		{"point", func(s *HiddenStatement) {
			s.Claims[1].At = append([]scalar(nil), s.Claims[1].At...)
			one := fr.One()
			s.Claims[1].At[0].Add(&s.Claims[1].At[0], &one)
		}},
		{"commitment", func(s *HiddenStatement) { s.Claims[1].Commitment = addPoint(s.Claims[1].Commitment, p.basis.q) }},
		{"compensating evaluation shifts", func(s *HiddenStatement) {
			s.Claims[0].Commitment = addPoint(s.Claims[0].Commitment, p.basis.q)
			s.Claims[1].Commitment.Sub(&s.Claims[1].Commitment, &p.basis.q)
		}},
		{"reordered", func(s *HiddenStatement) { s.Claims[0], s.Claims[2] = s.Claims[2], s.Claims[0] }},
		{"missing", func(s *HiddenStatement) { s.Claims = s.Claims[:2] }},
		{"duplicate", func(s *HiddenStatement) { s.Claims[1] = s.Claims[0] }},
	} {
		t.Run(test.name, func(t *testing.T) {
			changed := s
			changed.Claims = append([]HiddenClaim(nil), s.Claims...)
			test.change(&changed)
			if p.Verify(changed, proof) {
				t.Fatal("verified under an altered statement")
			}
		})
	}
}

func TestHiddenOpeningRejectsBadProofAndWitness(t *testing.T) {
	p, s, witness := hiddenFixture(t, 8, 2)
	proof, err := p.Prove(s, witness)
	if err != nil {
		t.Fatal(err)
	}
	alteredProof := func(offset int) []byte {
		result := bytes.Clone(proof)
		result[offset] ^= 1
		return result
	}
	for _, changed := range [][]byte{proof[:len(proof)-1], append(bytes.Clone(proof), 0),
		alteredProof(0), alteredProof(5), alteredProof(135), alteredProof(len(proof) - 1)} {
		if p.Verify(s, changed) {
			t.Fatal("accepted altered proof")
		}
	}
	nonCanonical := bytes.Clone(proof)
	for i := len(nonCanonical) - 32; i < len(nonCanonical); i++ {
		nonCanonical[i] = 255
	}
	if p.Verify(s, nonCanonical) {
		t.Fatal("accepted non-canonical field element")
	}
	one := fr.One()
	witness.EvaluationBlinds[1].Add(&witness.EvaluationBlinds[1], &one)
	if _, err := p.Prove(s, witness); err == nil {
		t.Fatal("accepted an inconsistent evaluation blind")
	}
	witness.EvaluationBlinds[1].Sub(&witness.EvaluationBlinds[1], &one)
	witness.TensorBlind.Add(&witness.TensorBlind, &one)
	if _, err := p.Prove(s, witness); err == nil {
		t.Fatal("accepted an inconsistent tensor blind")
	}
}
