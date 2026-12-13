package opening

import (
	"fmt"
	"math/bits"
)

// NewFoldedLayout selects an experimental, transcript-separated matrix policy.
// The linked decoder does not select this policy by default.
func NewFoldedLayout(l RankLayout) (*MatrixProofSystem, error) {
	p, err := NewJointLayout(l)
	if err != nil {
		return nil, err
	}
	p.folded = true
	return p, nil
}

type foldRow struct {
	tensor point
	a, b   []scalar
	blind  scalar
}

// Each round preserves the sum of row inner products up to two committed
// cross terms. Odd rows pass through. A non-nil reader selects verification.
func (p *MatrixProofSystem) foldOpenings(t transcript, s MatrixStatement, pending map[string][]pendingOpening, w map[string]matrix, blinds []scalar, wire *relationReader, profile *OpeningProfile) ([]byte, error) {
	prove := wire == nil
	size := len(p.parameters.basis.g)
	rows := make([]foldRow, len(p.g.order))
	var target point
	var targetBlind scalar
	var out []byte
	for i, name := range p.g.order {
		q := pending[name]
		st := openingStatement(t, name, s.TensorCommitments[i], q)
		hp := p.tensorParameters(name)
		red, err := hp.reduce(st, profile)
		if err != nil {
			return nil, err
		}
		t.absorb("row", red.t[:])
		weight := t.challenge("row-weight")
		target = addPoint(target, scalePoint(red.valueCommitment, weight))
		row := &rows[i]
		row.tensor = st.Tensor
		row.b = make([]scalar, size)
		for j := range red.b {
			row.b[j].Mul(&red.b[j], &weight)
		}
		// Short commitments share a prefix of the full basis. Test the
		// implied zero suffix with a random polynomial, including its first slot.
		if len(red.b) < size {
			z := t.challenge("suffix")
			power := z
			for j := len(red.b); j < size; j++ {
				row.b[j] = power
				power.Mul(&power, &z)
			}
		}
		if prove {
			values := w[name].data
			if !hp.VerifyVectorOpening(st.Tensor, values, blinds[i]) {
				return nil, fmt.Errorf("bad tensor %s", name)
			}
			row.a = make([]scalar, size)
			copy(row.a, values)
			row.blind = blinds[i]
			coeff := weight
			for j, claim := range st.Claims {
				check := hp.valueCommit(inner(values, weights(claim.At)), q[j].blind)
				if !check.Equal(&claim.Commitment) {
					return nil, fmt.Errorf("bad evaluation %s", name)
				}
				targetBlind = maskResponse(targetBlind, q[j].blind, coeff)
				coeff.Mul(&coeff, &red.rho)
			}
		}
	}
	for len(rows) > 1 {
		t.integer("rows", len(rows))
		var cross [2]point
		var masks [2]scalar
		if prove {
			var sums [2]scalar
			for i := 0; i+1 < len(rows); i += 2 {
				for j := 0; j < 2; j++ {
					v := inner(rows[i+j].a, rows[i+1-j].b)
					sums[j].Add(&sums[j], &v)
				}
			}
			for j := range sums {
				c, b, err := p.parameters.CommitEvaluation(sums[j])
				if err != nil {
					return nil, err
				}
				cross[j], masks[j] = c, b
			}
			out = appendPoints(out, cross[:]...)
		} else if !wire.points(cross[:]) {
			return nil, fmt.Errorf("invalid cross commitments")
		}
		t.group("left-right", cross[0])
		t.group("right-left", cross[1])
		x := t.challenge("fold")
		var inv scalar
		inv.Inverse(&x)
		for j, k := range []scalar{inv, x} {
			target = addPoint(target, scalePoint(cross[j], k))
			if prove {
				targetBlind = maskResponse(targetBlind, masks[j], k)
			}
		}
		for i := 0; i < len(rows); i += 2 {
			l := rows[i]
			if i+1 < len(rows) {
				r := rows[i+1]
				l.tensor = addPoint(l.tensor, scalePoint(r.tensor, x))
				for j := range l.b {
					l.b[j] = maskResponse(l.b[j], r.b[j], inv)
				}
				if prove {
					l.blind = maskResponse(l.blind, r.blind, x)
					for j := range l.a {
						l.a[j] = maskResponse(l.a[j], r.a[j], x)
					}
				}
			}
			rows[i/2] = l
		}
		rows = rows[:(len(rows)+1)/2]
	}
	row := rows[0]
	t.group("folded-tensor", row.tensor)
	t.group("folded-value", target)
	red := hiddenReduction{t: t, b: row.b, valueCommitment: target}
	if prove {
		proof, err := p.parameters.proveReduced(red, row.a, row.blind, targetBlind, profile)
		return append(out, proof...), err
	}
	rounds := bits.Len(uint(size)) - 1
	proof, ok := decodeHidden(wire.take(hiddenProofSize(rounds)), rounds)
	if !ok || !p.parameters.verifyReduced(red, row.tensor, proof) {
		return nil, fmt.Errorf("invalid folded opening")
	}
	return nil, nil
}
