package opening

import "fmt"

// Prove knowledge of openings of A_i and a residual blind d such that
// C = sum_i weight_i * a_i * B_i + d H. The tensor IPAs bind both A_i and B_i.
func dotChallenge(t *transcript, terms []jointTerm, c point, masks []point) scalar {
	for _, q := range terms {
		t.group("dot-left", q.a.commitment)
		t.group("dot-right", q.b.commitment)
	}
	t.group("dot-result", c)
	for _, m := range masks {
		t.group("dot-mask", m)
	}
	return t.challenge("dot-knowledge")
}

func (p HiddenParameters) proveDot(t *transcript, frame []byte, terms []jointTerm, c committedScalar) ([]byte, error) {
	n := len(terms)
	masks := make([]point, n+1)
	z := make([]scalar, 2*n+1)
	for i := range z {
		if _, err := z[i].SetRandom(); err != nil {
			return nil, err
		}
	}
	masks[n] = scalePoint(p.valueBlindGenerator, z[2*n])
	var expected, used scalar
	for i, q := range terms {
		masks[i] = p.valueCommit(z[2*i], z[2*i+1])
		var k scalar
		k.Mul(&q.weight, &z[2*i])
		masks[n] = addPoint(masks[n], scalePoint(q.b.commitment, k))
		k.Mul(&q.weight, &q.a.value)
		expected = maskResponse(expected, q.b.value, k)
		used = maskResponse(used, q.b.blind, k)
	}
	if !expected.Equal(&c.value) {
		return nil, fmt.Errorf("incorrect joint terminal product")
	}
	e := dotChallenge(t, terms, c.commitment, masks)
	for i, q := range terms {
		z[2*i] = maskResponse(z[2*i], q.a.value, e)
		z[2*i+1] = maskResponse(z[2*i+1], q.a.blind, e)
	}
	var d scalar
	d.Sub(&c.blind, &used)
	z[2*n] = maskResponse(z[2*n], d, e)
	return appendScalars(appendPoints(frame, masks...), z...), nil
}

func (p HiddenParameters) verifyDot(t *transcript, wire *relationReader, terms []jointTerm, c point) bool {
	n := len(terms)
	masks := make([]point, n+1)
	z := make([]scalar, 2*n+1)
	if !wire.points(masks) || !wire.scalars(z) {
		return false
	}
	e := dotChallenge(t, terms, c, masks)
	sum := scalePoint(p.valueBlindGenerator, z[2*n])
	for i, q := range terms {
		actual := p.valueCommit(z[2*i], z[2*i+1])
		want := addPoint(masks[i], scalePoint(q.a.commitment, e))
		if !actual.Equal(&want) {
			return false
		}
		var k scalar
		k.Mul(&q.weight, &z[2*i])
		sum = addPoint(sum, scalePoint(q.b.commitment, k))
	}
	want := addPoint(masks[n], scalePoint(c, e))
	return sum.Equal(&want)
}
