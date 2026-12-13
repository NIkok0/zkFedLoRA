package opening

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"
)

// Opt-in replay. Only public dimensions, byte counts and timers leave the test.
func TestBundleTrial(t *testing.T) { runBundleTrial(t, false) }
func TestFoldTrial(t *testing.T)   { runBundleTrial(t, true) }

func runBundleTrial(t *testing.T, compareFold bool) {
	root := os.Getenv("BUNDLE_ROOT")
	if root == "" {
		t.Skip("requires archived TinyStories witnesses")
	}
	must := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	fmt.Println("rank,trial,mode,relations,openings,commit_us,relations_us,openings_us,verify_us,ipa_generators_us,ipa_cross_us")
	for _, r := range []int{4, 5, 8} {
		capR := 4
		if r > 4 {
			capR = 8
		}
		var systems []*MatrixProofSystem
		for _, batched := range []bool{false, true} {
			p, err := NewMatrixProofSystem(MatrixConfig{8, 64, capR, false, batched})
			must(err)
			systems = append(systems, p)
		}
		joint, err := NewJointLayout(RankLayout{8, 64, capR, []int{capR}})
		must(err)
		systems = append(systems, joint)
		labels := []string{"point", "tensor", "joint"}
		if compareFold {
			folded, err := NewFoldedLayout(*joint.layout)
			must(err)
			systems = []*MatrixProofSystem{joint, folded}
			labels = []string{"joint", "fold"}
		}
		dir, round := "mandatory", 1
		if r == 5 {
			round = 2
		}
		if r == 8 {
			dir = "p0/fixed8"
			round = 2
		}
		for trial := 0; trial <= 6; trial++ {
			i := max(0, trial-1)
			path := filepath.Join(root, dir, fmt.Sprintf("private/v_proj/round-%d/client-%d/step-%d/witness.json", round, 7+2*(i/2), i%2))
			data, err := os.ReadFile(path)
			must(err)
			var raw struct{ X, G, A, B []int64 }
			must(json.Unmarshal(data, &raw))
			if len(raw.X) != 512 || len(raw.G) != 512 || len(raw.A) != 64*r || len(raw.B) != 64*r {
				t.Fatal("wrong dimensions")
			}
			fields := func(v []int64, cols, stride int) []scalar {
				out := make([]scalar, len(v)/cols*stride)
				for j, x := range v {
					out[j/cols*stride+j%cols].SetInt64(x)
				}
				return out
			}
			inputs := ProjectionInputs{fields(raw.X, 64, 64), fields(raw.G, 64, 64), fields(raw.A, 64*r, 64*capR), fields(raw.B, r, capR)}
			var digest [32]byte
			var shared MatrixStatement
			var sharedBlinds []scalar
			var commit time.Duration
			for pos := 0; pos < len(systems); pos++ {
				k := (i%3 + pos) % 3
				if i >= 3 {
					k = (i%3 + 3 - pos) % 3
				}
				if compareFold {
					k = (i + pos) % 2
				}
				p := systems[k]
				w, err := p.witness(inputs)
				must(err)
				d := privateOutputDigest(w)
				if pos > 0 && digest != d {
					t.Fatal("output mismatch")
				}
				digest = d
				start := time.Now()
				if !compareFold || pos == 0 {
					shared, sharedBlinds, err = p.commit(newTranscript("bundle-trial"), w)
					must(err)
					commit = time.Since(start)
				}
				s, b := shared, sharedBlinds
				var rel time.Duration
				var prof OpeningProfile
				start = time.Now()
				proof, err := p.provePhases(s, w, b, func() { rel = time.Since(start) }, &prof)
				must(err)
				op := time.Since(start) - rel
				start = time.Now()
				if !p.Verify(s, proof) {
					t.Fatal("invalid proof")
				}
				verify := time.Since(start)
				rb := 4
				for _, m := range p.g.relations {
					rb += relationBytes(logSize(p.g.dim(m.left).cols))
				}
				if p.layout != nil {
					size, _, err := p.layout.Sizes()
					must(err)
					if !p.folded && size != len(proof) {
						t.Fatal("layout mismatch")
					}
					rb = 4
					for _, g := range p.g.groups() {
						rb += 416*logSize(p.g.dim(p.g.relations[g[0]].left).cols) + 32*(6*len(g)+2)
					}
				}
				if compareFold {
					if systems[1-k].Verify(s, proof) {
						t.Fatal("accepted under other policy")
					}
					if p.folded {
						if len(proof)-rb != 1028 {
							t.Fatal("unexpected opening length")
						}
						swapped := append([]byte(nil), proof...)
						copy(swapped[rb:rb+32], proof[rb+32:rb+64])
						copy(swapped[rb+32:rb+64], proof[rb:rb+32])
						if p.Verify(s, swapped) {
							t.Fatal("accepted swapped cross commitments")
						}
					}
				}
				if trial > 0 {
					fmt.Printf("%d,%d,%s,%d,%d,%d,%d,%d,%d,%d,%d\n", r, trial, labels[k], rb, len(proof)-rb, commit.Microseconds(), rel.Microseconds(), op.Microseconds(), verify.Microseconds(), prof.IPAGeneratorFold.Microseconds(), prof.IPACrossTerms.Microseconds())
				}
				proof[len(proof)-1] ^= 1
				if p.Verify(s, proof) {
					t.Fatal("modified proof accepted")
				}
			}
		}
	}
}

func logSize(n int) int {
	k := 0
	for n > 1 {
		n /= 2
		k++
	}
	return k
}
