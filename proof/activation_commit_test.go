//go:build zkfed_width64 && zkfed_packed_statement && (zkfed_rank5 || zkfed_rank6)

package main

import (
	"bytes"
	"crypto/sha256"
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
)

type approvedSketch struct {
	x            [512]frontend.Variable
	tail         int64
	salt, commit fr.Element
}

func approveSketch(t *testing.T, a activationCircuit) approvedSketch {
	s := approvedSketch{x: a.X, tail: a.Tail.(int64)}
	_, err := s.salt.SetRandom()
	activationMust(t, err)
	x := make([]int64, 512)
	for i, v := range a.X {
		x[i] = v.(int64)
	}
	s.commit, err = sketchCommitment(x, s.tail, s.salt)
	activationMust(t, err)
	return s
}

func (s approvedSketch) wire() []byte {
	var buf bytes.Buffer
	for _, v := range s.x {
		var f fr.Element
		b := f.SetInt64(v.(int64)).Bytes()
		buf.Write(b[:])
	}
	b := fr.NewElement(uint64(s.tail))
	last := b.Bytes()
	buf.Write(last[:])
	return buf.Bytes()
}

func TestSketchCommitment(t *testing.T) {
	x := make([]int64, 512)
	x[0] = -(1 << 28)
	x[511] = 1<<28 - 1
	a, e := sketchCommitment(x, 1, fr.NewElement(1))
	activationMust(t, e)
	b, e := sketchCommitment(x, 1, fr.NewElement(2))
	activationMust(t, e)
	if a == b {
		t.Fatal("salt ignored")
	}
	if _, e = sketchCommitment(x, 1, fr.Element{}); e == nil {
		t.Fatal("zero salt")
	}
	x[511]++
	if _, e = sketchCommitment(x, 1, fr.NewElement(1)); e == nil {
		t.Fatal("invalid digit")
	}
}

func TestSketchBench(t *testing.T) {
	dir := os.Getenv("SKETCH_DATA")
	if dir == "" {
		t.Skip("requires all 64 local fixtures")
	}
	registry := registerSketches(t, dir, "v-opening")
	cache := map[[32]byte]approvedSketch{}
	for n := 1; n <= 32; n++ {
		for _, layer := range []string{"out", "v"} {
			name := fmt.Sprintf("%d-%s", n, layer)
			s := registry[name]
			if n == 1 || layer == "out" {
				cache[sha256.Sum256(s.wire())] = s
			}
		}
	}
	if len(cache) != 33 {
		t.Fatal("unexpected cache cardinality")
	}
	var provers [2]groth16Prover
	var keys [2]groth16.VerifyingKey
	for i := range provers {
		b, e := newAggregationErrorCircuit(4, rank)
		activationMust(t, e)
		b.LowRank = true
		var template frontend.Circuit = &activationCircuit{Base: b, BatchMetric: true}
		if i == 1 {
			template = &committedActivation{Base: b}
		}
		cs, e := frontend.Compile(curve.ScalarField(), r1cs.NewBuilder, template)
		activationMust(t, e)
		pk, vk, e := groth16.Setup(cs)
		activationMust(t, e)
		provers[i] = groth16Prover{cs, pk}
		keys[i] = vk
	}
	f, e := os.OpenFile(filepath.Join(dir, fmt.Sprintf("sketch_r%d.csv", rank)), os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	activationMust(t, e)
	defer f.Close()
	fmt.Fprintln(f, "round,layer,rank,mode,constraints,public_fields,metric_bytes,proof_bytes,prove_ms,verify_ms,commitment")
	for n := 1; n <= 32; n++ {
		for j, layer := range []string{"out", "v"} {
			if (layer == "v" && n >= 14 && n <= 19) != (rank == 6) {
				continue
			}
			name := fmt.Sprintf("%d-%s", n, layer)
			path := filepath.Join(dir, name)
			a := activationSample(t, path)
			a.Base.LowRank = true
			a.BatchMetric = true
			_, base, e := loadAggregationErrorPlan(filepath.Join(path, "plan.json"))
			activationMust(t, e)
			s := registry[name]
			wire := s.wire()
			id := sha256.Sum256(wire)
			for pos := 0; pos < 2; pos++ {
				i := (n + j + pos) % 2
				p := provers[i]
				private := committedActivation{Base: a.Base, X: a.X, Tail: a.Tail, Salt: s.salt, Digest: s.commit}
				var assignment frontend.Circuit = &a
				if i == 1 {
					assignment = &private
				}
				full, e := frontend.NewWitness(assignment, curve.ScalarField())
				activationMust(t, e)
				start := time.Now()
				proof, e := groth16.Prove(p.cs, p.pk, full)
				activationMust(t, e)
				prove := time.Since(start).Seconds() * 1000
				var buf bytes.Buffer
				_, e = proof.WriteTo(&buf)
				activationMust(t, e)
				verify := func(mode string, public frontend.Circuit, size int, commit string) {
					pub, e := frontend.NewWitness(public, curve.ScalarField(), frontend.PublicOnly())
					activationMust(t, e)
					start := time.Now()
					activationMust(t, groth16.Verify(proof, keys[i], pub))
					ms := time.Since(start).Seconds() * 1000
					_, e = fmt.Fprintf(f, "%d,%s,%d,%s,%d,%d,%d,%d,%.5f,%.5f,%s\n", n, layer, rank, mode, p.cs.GetNbConstraints(), p.cs.GetNbPublicVariables()-1, size, buf.Len(), prove, ms, commit)
					activationMust(t, e)
				}
				if i == 0 {
					public := &activationCircuit{Base: base, X: s.x, Tail: s.tail}
					cached, ok := cache[id]
					if !ok {
						t.Fatal("cache miss")
					}
					size := len(wire)
					if layer == "v" && n > 1 {
						size = len(id)
					}
					for k := 0; k < 2; k++ {
						if (n+j+k)%2 == 0 {
							verify("public", public, len(wire), "")
						} else {
							verify("cached", &activationCircuit{Base: base, X: cached.x, Tail: cached.tail}, size, "")
						}
					}
				} else {
					verify("private", &committedActivation{Base: base, Digest: s.commit}, 32, fieldHex(s.commit))
					other := registry["1-v"]
					if layer == "v" {
						other = registry["1-out"]
					} else if n > 1 {
						other = registry[fmt.Sprintf("%d-out", n-1)]
					}
					wrong, e := frontend.NewWitness(&committedActivation{Base: base, Digest: other.commit}, curve.ScalarField(), frontend.PublicOnly())
					activationMust(t, e)
					if groth16.Verify(proof, keys[i], wrong) == nil {
						t.Fatal("wrong version")
					}
					if n == 2 || n == 14 {
						private.Salt = fr.NewElement(1)
						bad, e := frontend.NewWitness(&private, curve.ScalarField())
						activationMust(t, e)
						if _, err := p.cs.Solve(bad); err == nil {
							t.Fatal("wrong opening")
						}
					}
				}
			}
		}
		t.Logf("rank %d round %d", rank, n)
	}
}

func registerSketches(t *testing.T, dir, opening string) map[string]approvedSketch {
	// Register the calibration versions before generating proofs. Both rank
	// builds use the same local opening for the invariant v projection.
	registry := map[string]approvedSketch{}
	for n := 1; n <= 32; n++ {
		for _, layer := range []string{"out", "v"} {
			name := fmt.Sprintf("%d-%s", n, layer)
			var a activationCircuit
			var m struct {
				Tail int64
				X    []int64
			}
			activationMust(t, readRoundJSON(filepath.Join(dir, name, "metric.json"), 65536, &m))
			if len(m.X) != 512 {
				t.Fatal("metric shape")
			}
			a.Tail = m.Tail
			for i, x := range m.X {
				a.X[i] = x
			}
			if layer == "v" && n > 1 {
				prior := registry["1-v"]
				if prior.x != a.X || prior.tail != m.Tail {
					t.Fatal("stale calibration version")
				}
				registry[name] = prior
				continue
			}
			s := approveSketch(t, a)
			if layer == "v" {
				path := filepath.Join(dir, opening)
				if rank == 5 {
					f, e := os.OpenFile(path, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
					activationMust(t, e)
					_, e = f.WriteString(fieldHex(s.salt))
					activationMust(t, e)
					activationMust(t, f.Close())
				} else {
					raw, e := os.ReadFile(path)
					activationMust(t, e)
					s.salt, e = decodeField(string(raw))
					activationMust(t, e)
					s.commit, e = sketchCommitment(m.X, m.Tail, s.salt)
					activationMust(t, e)
				}
			}
			registry[name] = s
		}
	}

	return registry
}
