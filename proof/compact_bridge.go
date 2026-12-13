package main

import (
	"fmt"
	"math/bits"

	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	"github.com/consensys/gnark/frontend"
)

// Experimental circuit. The verifier must derive the coordinates and both
// bridge challenges from the statement, never accept them from the prover.
type compactCircuit struct {
	Step                                    projectionCircuit
	TraceDigest, MaskDigest, Rho, Challenge frontend.Variable   `gnark:",public"`
	At                                      []frontend.Variable `gnark:",public"`
	Evaluation                              frontend.Variable   `gnark:",public"`
	TraceSalt, MaskSalt                     frontend.Variable
	Mask                                    [bridgeVectorSize]frontend.Variable
	DeltaY                                  [batch * outputWidth]frontend.Variable
	RawGradA                                [rank * outputWidth]frontend.Variable
	RawGradB                                [bridgeWidth * rank]frontend.Variable
	DeltaX                                  [batch * bridgeWidth]frontend.Variable
}

func newCompactCircuit() *compactCircuit {
	return &compactCircuit{At: make([]frontend.Variable, bits.Len(uint(bridgeVectorSize))-1)}
}

func (c *compactCircuit) Define(api frontend.API) error {
	if 1<<len(c.At) != bridgeVectorSize {
		return fmt.Errorf("invalid bridge dimension")
	}
	l := linkedCircuit{Step: c.Step, TraceDigest: c.TraceDigest, MaskDigest: c.MaskDigest, Rho: c.Rho, Challenge: c.Challenge, TraceSalt: c.TraceSalt, MaskSalt: c.MaskSalt, Mask: c.Mask, DeltaY: c.DeltaY, RawGradA: c.RawGradA, RawGradB: c.RawGradB, DeltaX: c.DeltaX}
	return l.defineResponse(api, c)
}

func (c *compactCircuit) assertEvaluation(api frontend.API, v []frontend.Variable) {
	for _, x := range c.At {
		for j := 0; j < len(v)/2; j++ {
			v[j] = api.Add(v[2*j], api.Mul(x, api.Sub(v[2*j+1], v[2*j])))
		}
		v = v[:len(v)/2]
	}
	api.AssertIsEqual(v[0], c.Evaluation)
}

func compactContext(statement []byte, rho, e fr.Element) [32]byte {
	a, b := rho.Bytes(), e.Bytes()
	return hashNative("compact-bridge-v1", statement, a[:], b[:])
}

// The compact response replaces both Response and BlindResponse. Other
// header fields stay fixed. The external verifier never reads either field.
func (b *linkedBundle) compactResponse(statement []byte, p linkedVerificationParameters) ([]byte, error) {
	rho, e, err := b.challenges(statement)
	if err != nil {
		return nil, err
	}
	claim, err := b.responseCommitment(p, rho, e)
	if err != nil {
		return nil, err
	}
	y, proof, err := p.mask.OpenMasked(compactContext(statement, rho, e), claim, b.Response[:], b.BlindResponse)
	if err != nil {
		return nil, err
	}
	encoded := y.Bytes()
	return append(encoded[:], proof...), nil
}

func (b *linkedBundle) verifyCompact(statement []byte, p linkedVerificationParameters, wire []byte) (*compactCircuit, error) {
	var y fr.Element
	if len(wire) < fr.Bytes || y.SetBytesCanonical(wire[:fr.Bytes]) != nil {
		return nil, fmt.Errorf("invalid compact evaluation")
	}
	rho, e, err := b.challenges(statement)
	if err != nil {
		return nil, err
	}
	claim, err := b.responseCommitment(p, rho, e)
	if err != nil {
		return nil, err
	}
	st := p.mask.MaskedEvaluationStatement(compactContext(statement, rho, e), claim, y)
	if !p.mask.Verify(st, wire[fr.Bytes:]) {
		return nil, fmt.Errorf("invalid compact opening")
	}
	c := newCompactCircuit()
	if len(c.At) != len(st.Claims[0].At) {
		return nil, fmt.Errorf("wrong query length")
	}
	for i, x := range st.Claims[0].At {
		c.At[i] = x
	}
	c.TraceDigest, c.MaskDigest, c.Rho, c.Challenge, c.Evaluation = b.TraceDigest, b.MaskDigest, rho, e, y
	return c, nil
}
