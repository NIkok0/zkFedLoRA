package opening

import (
	"fmt"
	"math/bits"
	"os"
	"testing"
	"time"
)

func TestWideBounds(t *testing.T) {
	for _, c := range []MatrixConfig{{8, 512, 4, true, true}, {16, 512, 4, false, true}, {8, 512, 16, false, true}, {8, 1024, 2, false, true}, {8, 96, 2, false, true}} {
		if _, err := NewMatrixProofSystem(c); err == nil {
			t.Fatal("accepted unsupported configuration", c)
		}
	}
	if _, err := NewFoldedLayout(RankLayout{16, 512, 4, []int{4}}); err == nil {
		t.Fatal("oversized fold")
	}
}

// Deterministic signed Q16 fixtures. Both modes receive the same padded
// factors and commitment randomness within a pair.
func TestProjectionScale(t *testing.T) {
	if os.Getenv("SCALE_RUN") != "1" {
		t.Skip("opt-in scale experiment")
	}
	must := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	for _, shape := range [][3]int{{8, 64, 4}, {8, 128, 4}, {8, 256, 4}, {8, 512, 4}, {8, 64, 2}, {8, 64, 5}, {8, 64, 8}, {8, 64, 16}, {16, 64, 4}, {32, 64, 4}, {64, 64, 4}} {
		n, d, r := shape[0], shape[1], shape[2]
		capR := 1 << bits.Len(uint(r-1))
		base, err := NewMatrixProofSystem(MatrixConfig{n, d, capR, false, true})
		must(err)
		fold, err := NewFoldedLayout(RankLayout{n, d, capR, []int{capR}})
		must(err)
		for trial := 0; trial <= 4; trial++ {
			in := privateFixture(n, d, r)
			in.X[0].SetInt64(int64(31 + trial*923))
			if capR != r {
				in.A = append(in.A, make([]scalar, (capR-r)*d)...)
				padded := make([]scalar, d*capR)
				for j := 0; j < d; j++ {
					copy(padded[j*capR:], in.B[j*r:(j+1)*r])
				}
				in.B = padded
			}
			w, err := base.witness(in)
			must(err)
			fw, err := fold.witness(in)
			must(err)
			if privateOutputDigest(w) != privateOutputDigest(fw) {
				t.Fatal("projection mismatch")
			}
			ctx := newTranscript("scale-v1")
			for _, v := range []int{n, d, r, trial} {
				ctx.integer("shape", v)
			}
			start := time.Now()
			s, b, err := base.commit(ctx, w)
			must(err)
			commit := time.Since(start)
			for pos := 0; pos < 2; pos++ {
				k := (trial + pos) % 2
				p := []*MatrixProofSystem{base, fold}[k]
				witness := []map[string]matrix{w, fw}[k]
				start = time.Now()
				proof, err := p.prove(s, witness, b)
				must(err)
				prove := time.Since(start)
				start = time.Now()
				if !p.Verify(s, proof) {
					t.Fatal("invalid matrix proof")
				}
				verify := time.Since(start)
				proof[len(proof)-1] ^= 1
				if p.Verify(s, proof) {
					t.Fatal("accepted modified matrix")
				}
				if trial > 0 {
					fmt.Printf("MATRIX,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d\n", n, d, r, capR, trial, pos, k, len(proof), commit.Microseconds(), prove.Microseconds(), verify.Microseconds())
				}
			}
			// Isolate the additional masked MLE opening. No linked arithmetic
			// circuit or training statement is asserted for these synthetic shapes.
			hp := base.parameters
			values := make([]scalar, len(hp.basis.g))
			for i := range values {
				_, err := values[i].SetRandom()
				must(err)
			}
			c, blind, err := hp.CommitVector(values)
			must(err)
			start = time.Now()
			y, proof, err := hp.OpenMasked(ctx, c, values, blind)
			must(err)
			prove := time.Since(start)
			start = time.Now()
			if !hp.Verify(hp.MaskedEvaluationStatement(ctx, c, y), proof) {
				t.Fatal("bad masked evaluation")
			}
			verify := time.Since(start)
			proof[len(proof)-1] ^= 1
			if hp.Verify(hp.MaskedEvaluationStatement(ctx, c, y), proof) {
				t.Fatal("accepted modified evaluation")
			}
			if trial > 0 {
				fmt.Printf("MASK,%d,%d,%d,%d,%d,%d,%d,%d\n", n, d, r, trial, len(values), len(proof)+32, prove.Microseconds(), verify.Microseconds())
			}
		}
	}
}
