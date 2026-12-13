package opening

import "testing"

func TestFoldFrames(t *testing.T) {
	for _, l := range []RankLayout{{2, 8, 2, []int{2}}, {2, 8, 3, []int{2, 1}}, {4, 8, 1, []int{1}}} {
		p, err := NewFoldedLayout(l)
		if err != nil {
			t.Fatal(err)
		}
		s, b, err := p.Prove([32]byte{1}, privateFixture(l.Tokens, l.Width, l.Rank))
		if err != nil {
			t.Fatal(err)
		}
		if !p.Verify(s, b) {
			t.Fatal("valid proof rejected")
		}
		for _, bad := range [][]byte{nil, b[:len(b)-1], append(append([]byte{}, b...), 0)} {
			if p.Verify(s, bad) {
				t.Fatal("invalid frame accepted")
			}
		}
		s.Context[0] ^= 1
		if p.Verify(s, b) {
			t.Fatal("wrong context")
		}
		s.Context[0] ^= 1
		s.TensorCommitments[0], s.TensorCommitments[1] = s.TensorCommitments[1], s.TensorCommitments[0]
		if p.Verify(s, b) {
			t.Fatal("reordered tensors")
		}
	}
}
