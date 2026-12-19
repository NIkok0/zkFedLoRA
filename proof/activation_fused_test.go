//go:build zkfed_width64 && zkfed_packed_statement && (zkfed_rank5 || zkfed_rank6)

package main

import (
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/consensys/gnark/backend/groth16"
	bn "github.com/consensys/gnark/backend/groth16/bn254"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
)

// Boundary controls differ by a single redundant equality. They are
// benchmark-only circuits, never selected by the production relation.
type boundaryControl struct {
	C     committedActivation
	Extra int `gnark:"-"`
}

func (c *boundaryControl) Define(api frontend.API) error {
	if err := c.C.Define(api); err != nil {
		return err
	}
	for i := 0; i < c.Extra; i++ {
		api.AssertIsEqual(c.C.Base.Weights[0], 1)
	}
	return nil
}

type rangeArm struct {
	mode           string
	private, fused bool
	target         int
	groth16Prover
	vk groth16.VerifyingKey
}

func (a *rangeArm) assignment(c activationCircuit, s approvedSketch) frontend.Circuit {
	c.Base.LowRank = true
	c.BatchMetric = true
	c.BatchFactors = a.fused
	if !a.private {
		return &c
	}
	p := committedActivation{Base: c.Base, BatchFactors: a.fused, X: c.X, Tail: c.Tail, Salt: s.salt, Digest: s.commit}
	if a.target > 0 {
		return &boundaryControl{C: p}
	}
	return &p
}
func (a *rangeArm) setup(t *testing.T) {
	b, e := newAggregationErrorCircuit(4, rank)
	activationMust(t, e)
	template := a.assignment(activationCircuit{Base: b}, approvedSketch{})
	compile := func() {
		a.cs, e = frontend.Compile(curve.ScalarField(), r1cs.NewBuilder, template)
		activationMust(t, e)
	}
	compile()
	if a.target > 0 {
		template.(*boundaryControl).Extra = a.target - a.cs.GetNbConstraints()
		compile()
		if a.cs.GetNbConstraints() != a.target {
			t.Fatal("incorrect boundary")
		}
	}
	a.pk, a.vk, e = groth16.Setup(a.cs)
	activationMust(t, e)
	t.Log(a.mode, a.cs.GetNbConstraints(), a.pk.(*bn.ProvingKey).Domain.Cardinality)
}

func TestFusedBench(t *testing.T) {
	dir := os.Getenv("FUSED_DATA")
	if dir == "" {
		t.Skip("private data required")
	}
	registry := registerSketches(t, dir, "fused-opening")
	arms := []rangeArm{{mode: "public"}, {mode: "private", private: true}, {mode: "public_joint", fused: true}, {mode: "private_joint", private: true, fused: true}}
	if rank == 5 {
		arms = append(arms, rangeArm{mode: "lower", private: true, fused: true, target: 262144}, rangeArm{mode: "upper", private: true, fused: true, target: 262145})
	}
	for i := range arms {
		arms[i].setup(t)
	}
	f, e := os.OpenFile(filepath.Join(dir, fmt.Sprintf("fused_r%d.csv", rank)), os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	activationMust(t, e)
	defer f.Close()
	fmt.Fprintln(f, "round,layer,rank,mode,constraints,domain,public_fields,proof_bytes,prove_ms,verify_ms,commitment")
	trial := 0
	for n := 1; n <= 32; n++ {
		for _, layer := range []string{"out", "v"} {
			if (layer == "v" && n >= 14 && n <= 19) != (rank == 6) {
				continue
			}
			name := fmt.Sprintf("%d-%s", n, layer)
			path := filepath.Join(dir, name)
			sample := activationSample(t, path)
			_, base, e := loadAggregationErrorPlan(filepath.Join(path, "plan.json"))
			activationMust(t, e)
			s := registry[name]
			run := func(i int) {
				a := &arms[i]
				full, e := frontend.NewWitness(a.assignment(sample, s), curve.ScalarField())
				activationMust(t, e)
				public := activationCircuit{Base: base, Tail: s.tail, X: s.x}
				pub, e := frontend.NewWitness(a.assignment(public, s), curve.ScalarField(), frontend.PublicOnly())
				activationMust(t, e)
				fmt.Printf("BEGIN,%d,%s,%d,%s\n", n, layer, rank, a.mode)
				start := time.Now()
				proof, e := groth16.Prove(a.cs, a.pk, full)
				activationMust(t, e)
				ms := time.Since(start).Seconds() * 1000
				var buf bytes.Buffer
				_, e = proof.WriteTo(&buf)
				activationMust(t, e)
				start = time.Now()
				activationMust(t, groth16.Verify(proof, a.vk, pub))
				verify := time.Since(start).Seconds() * 1000
				digest := ""
				if a.private {
					digest = fieldHex(s.commit)
					other := registry["1-v"]
					if layer == "v" {
						other = registry["1-out"]
					} else if n > 1 {
						other = registry[fmt.Sprintf("%d-out", n-1)]
					}
					wrong, e := frontend.NewWitness(a.assignment(public, other), curve.ScalarField(), frontend.PublicOnly())
					activationMust(t, e)
					if groth16.Verify(proof, a.vk, wrong) == nil {
						t.Fatal("wrong commitment accepted")
					}
				}
				_, e = fmt.Fprintf(f, "%d,%s,%d,%s,%d,%d,%d,%d,%.5f,%.5f,%s\n", n, layer, rank, a.mode, a.cs.GetNbConstraints(), a.pk.(*bn.ProvingKey).Domain.Cardinality, a.cs.GetNbPublicVariables()-1, buf.Len(), ms, verify, digest)
				activationMust(t, e)
			}
			order := [4][4]int{{0, 1, 3, 2}, {1, 2, 0, 3}, {2, 3, 1, 0}, {3, 0, 2, 1}}
			for _, i := range order[trial%4] {
				run(i)
			}
			if rank == 5 && trial < 8 {
				run(4 + trial%2)
				run(5 - trial%2)
			}
			trial++
		}
	}
}
