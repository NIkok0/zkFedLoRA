package opening

import (
	"encoding/json"
	"fmt"
	"math/bits"
	"os"
	"slices"
	"testing"
)

// Use the actual activation, gradient and factor arrays of each rank.
func replayInput(t *testing.T, r int) ProjectionInputs {
	path := os.Getenv("ZKFED_LAYOUT_ROOT")
	if path == "" {
		return privateFixture(8, 64, r)
	}
	data, err := os.ReadFile(fmt.Sprintf("%s/%d/witness.json", path, r))
	if err != nil {
		t.Fatal(err)
	}
	var w struct{ X, G, A, B []int64 }
	if err = json.Unmarshal(data, &w); err != nil {
		t.Fatal(err)
	}
	if len(w.X) != 512 || len(w.G) != 512 || len(w.A) != r*64 || len(w.B) != r*64 {
		t.Fatal("need 8x64 rank-matched witness")
	}
	v := privateFixture(8, 64, r)
	for i := range v.X {
		v.X[i].SetInt64(w.X[i])
		v.G[i].SetInt64(w.G[i])
	}
	for i := range v.A {
		v.A[i].SetInt64(w.A[i])
		v.B[i].SetInt64(w.B[i])
	}
	return v
}

func checkLayout(t *testing.T, l RankLayout, in ProjectionInputs) {
	t.Helper()
	p, err := NewJointLayout(l)
	if err != nil {
		t.Fatal(err)
	}
	st, frame, openings, err := p.ProveWithOpenings([32]byte{42}, in)
	if err != nil || !p.Verify(st, frame) {
		t.Fatalf("failed proof %v: %v", l, err)
	}
	m, h, err := l.Sizes()
	if err != nil || m != len(frame) {
		t.Fatalf("size prediction %v %d vs %d", err, m, len(frame))
	}
	// Direct dense computation with the unpadded logical rank.
	n, d, r := l.Tokens, l.Width, l.Rank
	ref := projectionGraph(n, d, r, false).fillWitness(map[string]matrix{
		"X": {n, d, in.X}, "G": {n, d, in.G}, "A": {r, d, in.A}, "B": {d, r, in.B}})
	got := map[string][]scalar{}
	for i, name := range p.TensorNames() {
		got[name] = openings[i].Values
	}
	for _, name := range []string{"DeltaY", "DeltaX", "GradA", "GradB"} {
		joined := make([]scalar, len(ref[name].data))
		off := 0
		for i, b := range l.Blocks {
			vals := got[blockName(name, i)]
			for j, x := range vals {
				switch name {
				case "DeltaY", "DeltaX":
					joined[j].Add(&joined[j], &x)
				case "GradA", "GradB":
					k, idx := off+j/d, off*d+j
					if name == "GradB" {
						k = off + j%b
						idx = j/b*r + k
					}
					if k >= r {
						if !x.IsZero() {
							t.Fatal("nonzero padded gradient")
						}
						continue
					}
					joined[idx] = x
				}
			}
			off += b
		}
		if !slices.Equal(joined, ref[name].data) {
			t.Fatalf("dense mismatch %s %v", name, l)
		}
	}
	t.Logf("SIZE %d,%v,%d,%d,%d", r, l.Blocks, m, h, m+h+164)
}

func TestLayoutSweep(t *testing.T) {
	if os.Getenv("ZKFED_LAYOUT_ROOT") == "" {
		t.Skip("private replay")
	}
	for _, r := range []int{5, 7, 9, 15, 17, 31, 33} {
		in := replayInput(t, r)
		best, err := ChooseLayout(8, 64, r)
		if err != nil {
			t.Fatal(err)
		}
		var binary []int
		for left := r; left > 0; {
			b := 1 << (bits.Len(uint(left)) - 1)
			binary = append(binary, b)
			left -= b
		}
		t.Logf("BEST %d,%v", r, best.Blocks)
		seen := map[string]bool{}
		for _, blocks := range [][]int{{1 << bits.Len(uint(r-1))}, binary, best.Blocks} {
			key := fmt.Sprint(blocks)
			if !seen[key] {
				checkLayout(t, RankLayout{8, 64, r, blocks}, in)
				seen[key] = true
			}
		}
	}
}

func TestLayoutValidation(t *testing.T) {
	for _, blocks := range [][]int{nil, {8}, {8, 3}, {4, 8}, {8, 1, 1}} {
		if _, err := NewJointLayout(RankLayout{8, 64, 9, blocks}); err == nil {
			t.Fatal(blocks)
		}
	}
	for _, r := range []int{5, 7, 9, 15, 17, 31, 33} {
		l, err := ChooseLayout(8, 64, r)
		if err != nil {
			t.Fatal(err)
		}
		m, h, err := l.Sizes()
		a, b, _ := (RankLayout{8, 64, r, []int{1 << bits.Len(uint(r-1))}}).Sizes()
		if err != nil || m+h > a+b {
			t.Fatal(l)
		}
		t.Log(r, l.Blocks, m+h+164)
	}
	checkLayout(t, RankLayout{8, 64, 15, []int{8, 8}}, privateFixture(8, 64, 15))
}

func TestLayoutRejectsReinterpretation(t *testing.T) {
	l := RankLayout{Tokens: 8, Width: 16, Rank: 15, Blocks: []int{8, 8}}
	p, err := NewJointLayout(l)
	if err != nil {
		t.Fatal(err)
	}
	input := privateFixture(8, 16, 15)
	st, raw, err := p.Prove([32]byte{1}, input)
	if err != nil || !p.Verify(st, raw) {
		t.Fatalf("valid layout: %v", err)
	}
	// Same commitment count, physical block sizes and generators, different logical rank.
	l.Rank = 16
	changed, err := NewJointLayout(l)
	if err != nil {
		t.Fatal(err)
	}
	if changed.Verify(st, raw) {
		t.Fatal("accepted a different logical rank")
	}
	l.Blocks = []int{16}
	single, err := NewJointLayout(l)
	if err != nil {
		t.Fatal(err)
	}
	if single.Verify(st, raw) {
		t.Fatal("accepted wrong partition")
	}
	input.B = input.B[1:]
	if _, _, err := p.Prove([32]byte{1}, input); err == nil {
		t.Fatal("accepted malformed B")
	}
}
