//go:build zkfed_width64 && zkfed_packed_statement && (zkfed_rank5 || zkfed_rank6)

package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func activationMust(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

func activationSample(t *testing.T, dir string) activationCircuit {
	var w aggregationErrorWitness
	var m struct {
		Tail int64
		X    []int64
	}
	read := func(name string, target any) {
		b, e := os.ReadFile(filepath.Join(dir, name+".json"))
		activationMust(t, e)
		activationMust(t, json.Unmarshal(b, target))
	}
	read("witness", &w)
	read("metric", &m)
	_, b, e := loadAggregationErrorPlan(filepath.Join(dir, "plan.json"))
	activationMust(t, e)
	if len(m.X) != 512 || len(w.Clients) != 4 {
		t.Fatal("shape")
	}
	for i, a := range w.Clients {
		activationMust(t, fillAggregationFactors(b.Clients[i].A[:], b.Clients[i].B[:], a, rank))
	}
	activationMust(t, fillAggregationFactors(b.Candidate.A, b.Candidate.B, w.Candidate, rank))
	c := activationCircuit{Base: b, Tail: m.Tail}
	for i, x := range m.X {
		c.X[i] = x
	}
	return c
}

func activationMode(c *activationCircuit, mode string) frontend.Circuit {
	c.Base.LowRank = mode != "dense"
	c.BatchFactors = mode == "joint"
	c.BatchMetric = mode == "batch" || c.BatchFactors
	c.SeparateGram = mode == "separate"
	if mode == "parameter" {
		return &c.Base
	}
	return c
}

func TestActivationBench(t *testing.T) {
	dir := os.Getenv("ACTIVATION_DATA")
	if dir == "" {
		t.Skip("set ACTIVATION_DATA to private fixtures")
	}
	cases := []string{"2-out", "2-v", "12-out", "12-v", "14-out", "19-out"}
	if rank == 6 {
		cases = []string{"14-v", "19-v"}
	}
	modes := []string{"parameter", "shared", "separate", "dense"}
	prefix := "activation"
	if os.Getenv("ACTIVATION_BATCH_ONLY") == "1" {
		modes = []string{"batch"}
		prefix = "activation_batch"
	}
	f, e := os.OpenFile(filepath.Join(dir, fmt.Sprintf("%s_r%d.csv", prefix, rank)), os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	activationMust(t, e)
	defer f.Close()
	fmt.Fprintln(f, "rank,sample,mode,constraints,public_fields,setup_ms,prove_ms,verify_ms,proof_bytes")
	for _, mode := range modes {
		base, e := newAggregationErrorCircuit(4, rank)
		activationMust(t, e)
		cs, e := frontend.Compile(curve.ScalarField(), r1cs.NewBuilder, activationMode(&activationCircuit{Base: base}, mode))
		activationMust(t, e)
		start := time.Now()
		pk, vk, e := groth16.Setup(cs)
		activationMust(t, e)
		setup := time.Since(start).Seconds() * 1000
		for _, name := range cases {
			a := activationSample(t, filepath.Join(dir, name))
			full, e := frontend.NewWitness(activationMode(&a, mode), curve.ScalarField())
			activationMust(t, e)
			pub, e := full.Public()
			activationMust(t, e)
			start = time.Now()
			proof, e := groth16.Prove(cs, pk, full)
			activationMust(t, e)
			prove := time.Since(start).Seconds() * 1000
			var buf bytes.Buffer
			_, e = proof.WriteTo(&buf)
			activationMust(t, e)
			start = time.Now()
			e = groth16.Verify(proof, vk, pub)
			activationMust(t, e)
			verify := time.Since(start).Seconds() * 1000
			if mode != "parameter" {
				a.X[0] = a.X[0].(int64) + 1
				wrong, e := frontend.NewWitness(&a, curve.ScalarField(), frontend.PublicOnly())
				activationMust(t, e)
				if groth16.Verify(proof, vk, wrong) == nil {
					t.Fatal("modified metric accepted")
				}
			}
			line := fmt.Sprintf("%d,%s,%s,%d,%d,%.4f,%.4f,%.4f,%d", rank, name, mode, cs.GetNbConstraints(), cs.GetNbPublicVariables()-1, setup, prove, verify, buf.Len())
			t.Log(line)
			fmt.Fprintln(f, line)
		}
	}
}

func TestActivationGates(t *testing.T) {
	for _, mode := range []string{"dense", "shared", "separate", "batch", "joint"} {
		b, e := newAggregationErrorCircuit(4, rank)
		activationMust(t, e)
		cs, e := frontend.Compile(curve.ScalarField(), r1cs.NewBuilder, activationMode(&activationCircuit{Base: b}, mode))
		activationMust(t, e)
		for _, tc := range []struct {
			name                    string
			magnitude, tail, x0, x1 int64
			pass                    bool
		}{
			{"signed-factors", 0, 1, 0, 0, true},
			{"isotropic", 4096, 1, 0, 0, true}, {"activation", 4096, 1, 100, 0, false},
			{"parameter", 8192, 0, 0, 1, false}, {"empty", 0, 0, 0, 0, false},
			{"signed", 4096, 1, 0, -100, true}, {"overflow", 0, 1, 1 << 28, 0, false},
		} {
			zero := roundAdapter{make([]int64, rank*64), make([]int64, 64*rank)}
			a := roundAdapter{make([]int64, rank*64), make([]int64, 64*rank)}
			if tc.name == "signed-factors" {
				for i := range zero.A {
					zero.A[i] = int64(i%2)*(1<<32-1) - (1 << 31)
					zero.B[i] = -1 - zero.A[i]
				}
			}
			a.A[0] = tc.magnitude
			a.B[0] = tc.magnitude
			plan := aggregationErrorPlan{Version: aggregationErrorVersion, RoundState: strings.Repeat("00", 32), CandidateDigest: hexDigest(zero.digest()), MaxSquaredResidual: "1180591620717411"}
			clients := []roundAdapter{a, zero, zero, zero}
			if tc.name == "signed-factors" {
				clients[0] = zero
			}
			for i, x := range clients {
				plan.Clients = append(plan.Clients, aggregationErrorClient{uint64(i + 1), hexDigest(x.digest()), 1})
			}
			base, err := plan.assignment()
			activationMust(t, err)
			for i, x := range clients {
				activationMust(t, fillAggregationFactors(base.Clients[i].A[:], base.Clients[i].B[:], x, rank))
			}
			activationMust(t, fillAggregationFactors(base.Candidate.A, base.Candidate.B, zero, rank))
			c := activationCircuit{Base: base, Tail: tc.tail}
			for i := range c.X {
				c.X[i] = 0
			}
			c.X[0], c.X[1] = tc.x0, tc.x1
			w, err := frontend.NewWitness(activationMode(&c, mode), curve.ScalarField())
			activationMust(t, err)
			_, err = cs.Solve(w)
			if (err == nil) != tc.pass {
				t.Fatalf("%s %s: %v", mode, tc.name, err)
			}
		}
	}
}
