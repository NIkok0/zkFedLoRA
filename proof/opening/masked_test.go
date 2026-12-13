package opening

import "testing"

func TestMaskedEvaluation(t *testing.T) {
	p, err := NewHiddenParameters(8)
	if err != nil {
		t.Fatal(err)
	}
	a := make([]scalar, 8)
	for i := range a {
		a[i].SetUint64(uint64(i + 1))
	}
	c, b, err := p.CommitVector(a)
	if err != nil {
		t.Fatal(err)
	}
	ctx := [32]byte{7}
	y, proof, err := p.OpenMasked(ctx, c, a, b)
	if err != nil {
		t.Fatal(err)
	}
	verify := func() bool { return p.Verify(p.MaskedEvaluationStatement(ctx, c, y), proof) }
	if !verify() {
		t.Fatal("round trip")
	}
	ctx[0]++
	if verify() {
		t.Fatal("wrong context")
	}
	ctx[0]--
	y.Add(&y, &a[0])
	if verify() {
		t.Fatal("wrong evaluation")
	}
	a[0].SetZero()
	if _, _, err := p.OpenMasked(ctx, c, a, b); err == nil {
		t.Fatal("wrong witness")
	}
	if _, _, err := p.OpenMasked(ctx, c, a[:7], b); err == nil {
		t.Fatal("wrong dimension")
	}
}
