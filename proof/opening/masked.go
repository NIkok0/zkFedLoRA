package opening

import (
	"fmt"
	"math/bits"
)

// MaskedEvaluationStatement derives the query from a fixed commitment.
// Only use for already masked vectors: the evaluation is public.
func (p HiddenParameters) MaskedEvaluationStatement(ctx [32]byte, c point, y scalar) HiddenStatement {
	t := newTranscript("masked-response-mle-v1")
	t.absorb("context", ctx[:])
	t.group("response", c)
	n := len(p.basis.g)
	t.integer("dimension", n)
	at := make([]scalar, bits.Len(uint(n))-1)
	for i := range at {
		at[i] = t.challenge("coordinate")
	}
	return HiddenStatement{Context: t, Tensor: c, Claims: []HiddenClaim{{At: at, Commitment: p.valueCommit(y, scalar{})}}}
}

func (p HiddenParameters) OpenMasked(ctx [32]byte, c point, a []scalar, blind scalar) (scalar, []byte, error) {
	if len(a) != len(p.basis.g) || len(a) == 0 {
		return scalar{}, nil, fmt.Errorf("masked vector length")
	}
	st := p.MaskedEvaluationStatement(ctx, c, scalar{})
	y := inner(a, weights(st.Claims[0].At))
	st.Claims[0].Commitment = p.valueCommit(y, scalar{})
	proof, err := p.Prove(st, HiddenWitness{Values: a, TensorBlind: blind, EvaluationBlinds: []scalar{{}}})
	return y, proof, err
}
