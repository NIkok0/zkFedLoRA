//go:build zkfed_packed_statement && (zkfed_width64 || zkfed_width128 || zkfed_width256 || zkfed_width512)

package main

import (
	"bytes"
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"strconv"
	"testing"
	"time"

	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	"github.com/consensys/gnark/backend/groth16"
	bn "github.com/consensys/gnark/backend/groth16/bn254"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
)

func scaleMust(t *testing.T, e error) {
	t.Helper()
	if e != nil {
		t.Fatal(e)
	}
}

// Synthetic small signed inputs keep both residuals inside the same bounds.
func scaleSample(t *testing.T, n, trial int) committedActivation {
	rng := rand.New(rand.NewSource(335000 + int64(trial)))
	draw := func() roundAdapter {
		a := roundAdapter{make([]int64, rank*outputWidth), make([]int64, rank*inputWidth)}
		for _, v := range [][]int64{a.A, a.B} {
			for i := range v {
				v[i] = rng.Int63n(65) - 32
			}
		}
		return a
	}
	target := draw()
	plan := aggregationErrorPlan{Version: aggregationErrorVersion, RoundState: fmt.Sprintf("%064x", trial+1),
		CandidateDigest: hexDigest(target.digest()), MaxSquaredResidual: activationLimit(n).String()}
	clients := make([]roundAdapter, n)
	for i := range clients {
		clients[i] = draw()
		plan.Clients = append(plan.Clients, aggregationErrorClient{uint64(i + 1), hexDigest(clients[i].digest()), 1})
	}
	b, e := plan.assignment()
	scaleMust(t, e)
	for i, x := range clients {
		scaleMust(t, fillAggregationFactors(b.Clients[i].A[:], b.Clients[i].B[:], x, rank))
	}
	scaleMust(t, fillAggregationFactors(b.Candidate.A, b.Candidate.B, target, rank))
	salt := fr.NewElement(uint64(trial + 1)) // public reproducible fixture only
	c := committedActivation{Base: b, Salt: salt, Tail: 1 << 47}
	x := make([]int64, len(c.X))
	for i := range x {
		x[i] = rng.Int63n(1<<23) - 1<<22
		c.X[i] = x[i]
	}
	c.Digest, e = sketchCommitment(x, 1<<47, salt)
	scaleMust(t, e)
	return c
}

func TestJointScale(t *testing.T) {
	folder := os.Getenv("SCALE_FOLDER")
	if folder == "" {
		t.Skip("offline benchmark")
	}
	n, e := strconv.Atoi(os.Getenv("SCALE_CLIENTS"))
	scaleMust(t, e)
	f, e := os.OpenFile(filepath.Join(folder, fmt.Sprintf("scale_%d_%d_%d.csv", inputWidth, rank, n)), os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	scaleMust(t, e)
	defer f.Close()
	fmt.Fprintln(f, "width,rank,clients,mode,trial,constraints,domain,prove_ms,verify_ms,proof_bytes")
	modes := []string{"dense", "shared"}
	if os.Getenv("SCALE_ABLATE") == "1" {
		modes = append(modes, "separate", "bits")
	}
	ps := make([]groth16Prover, len(modes))
	vs := make([]groth16.VerifyingKey, len(modes))
	for i, mode := range modes {
		b, e := newAggregationErrorCircuit(n, rank)
		scaleMust(t, e)
		c := committedActivation{Base: b, Dense: mode == "dense", Separate: mode == "separate", BatchFactors: mode != "bits"}
		cs, e := frontend.Compile(curve.ScalarField(), r1cs.NewBuilder, &c)
		scaleMust(t, e)
		t.Log(inputWidth, rank, n, mode, cs.GetNbConstraints())
		if os.Getenv("SCALE_SCREEN") == "1" {
			if _, e = fmt.Fprintf(f, "%d,%d,%d,%s,-1,%d,0,0,0,0\n", inputWidth, rank, n, mode, cs.GetNbConstraints()); e != nil {
				t.Fatal(e)
			}
			continue
		}
		pk, vk, e := groth16.Setup(cs)
		scaleMust(t, e)
		if os.Getenv("SCALE_HOLDOUT") == "forecast" || os.Getenv("SCALE_HOLDOUT") == "relative" {
			key := pk.(*bn.ProvingKey)
			committed := 0
			for _, ck := range key.CommitmentKeys {
				committed += len(ck.Basis)
			}
			if len(key.G1.B) != len(key.G2.B) {
				t.Fatal("B length mismatch")
			}
			path := filepath.Join(folder, fmt.Sprintf("key_%d_%d_%d_%s.csv", inputWidth, rank, n, mode))
			data := fmt.Sprintf("a,b,k,z,committed\n%d,%d,%d,%d,%d\n", len(key.G1.A), len(key.G1.B), len(key.G1.K), len(key.G1.Z), committed)
			scaleMust(t, os.WriteFile(path, []byte(data), 0600))
		}
		ps[i] = groth16Prover{cs, pk}
		vs[i] = vk
	}
	if os.Getenv("SCALE_SCREEN") == "1" {
		return
	}
	trials, offset := 4, 0
	if os.Getenv("SCALE_HOLDOUT") == "1" {
		trials, offset = 6, 1000
	} else if os.Getenv("SCALE_HOLDOUT") == "disagreement" {
		trials, offset = 6, 2000
	} else if os.Getenv("SCALE_HOLDOUT") == "forecast" {
		trials, offset = 6, 3000
	} else if os.Getenv("SCALE_HOLDOUT") == "relative" {
		trials, offset = 6, 4000
	}
	for j := 0; j <= trials; j++ {
		a := scaleSample(t, n, j+offset)
		full, e := frontend.NewWitness(&a, curve.ScalarField())
		scaleMust(t, e)
		pub, e := full.Public()
		scaleMust(t, e)
		for pos := range modes {
			i := (pos + j) % len(modes)
			p := ps[i]
			start := time.Now()
			proof, e := groth16.Prove(p.cs, p.pk, full)
			scaleMust(t, e)
			gen := time.Since(start).Seconds() * 1000
			start = time.Now()
			scaleMust(t, groth16.Verify(proof, vs[i], pub))
			verify := time.Since(start).Seconds() * 1000
			var buf bytes.Buffer
			_, e = proof.WriteTo(&buf)
			scaleMust(t, e)
			if groth16.Verify(proof, vs[(i+1)%len(vs)], pub) == nil {
				t.Fatal("wrong key accepted")
			}
			_, e = fmt.Fprintf(f, "%d,%d,%d,%s,%d,%d,%d,%.6f,%.6f,%d\n", inputWidth, rank, n, modes[i], j, p.cs.GetNbConstraints(), p.pk.(*bn.ProvingKey).Domain.Cardinality, gen, verify, buf.Len())
			scaleMust(t, e)
		}
	}
}

// Check each inequality independently with a one-entry residual. The metric
// observes either its active row or a row orthogonal to it.
func TestJointScaleGates(t *testing.T) {
	const n = 2
	base, e := newAggregationErrorCircuit(n, rank)
	scaleMust(t, e)
	cs, e := frontend.Compile(curve.ScalarField(), r1cs.NewBuilder, &committedActivation{Base: base, BatchFactors: true})
	scaleMust(t, e)
	t.Log("shared", inputWidth, rank, n, cs.GetNbConstraints())
	for _, tc := range []struct {
		denom, row int
		pass       bool
	}{{1000, 1, true}, {1000, 0, false}, {250, 1, false}} {
		makeZero := func() roundAdapter {
			return roundAdapter{make([]int64, rank*outputWidth), make([]int64, rank*inputWidth)}
		}
		zero, a := makeZero(), makeZero()
		a.A[0] = 1
		a.B[0] = int64(n<<32) / int64(tc.denom)
		p := aggregationErrorPlan{Version: aggregationErrorVersion, RoundState: fmt.Sprintf("%064x", 55), CandidateDigest: hexDigest(zero.digest()), MaxSquaredResidual: activationLimit(n).String(),
			Clients: []aggregationErrorClient{{1, hexDigest(a.digest()), 1}, {2, hexDigest(zero.digest()), 1}}}
		b, e := p.assignment()
		scaleMust(t, e)
		for i, v := range []roundAdapter{a, zero} {
			scaleMust(t, fillAggregationFactors(b.Clients[i].A[:], b.Clients[i].B[:], v, rank))
		}
		scaleMust(t, fillAggregationFactors(b.Candidate.A, b.Candidate.B, zero, rank))
		salt := fr.NewElement(17)
		c := committedActivation{Base: b, Salt: salt, Tail: 0, BatchFactors: true}
		x := make([]int64, len(c.X))
		x[tc.row] = 1 << 24
		for i, v := range x {
			c.X[i] = v
		}
		c.Digest, e = sketchCommitment(x, 0, salt)
		scaleMust(t, e)
		w, e := frontend.NewWitness(&c, curve.ScalarField())
		scaleMust(t, e)
		_, e = cs.Solve(w)
		if (e == nil) != tc.pass {
			t.Fatalf("case %+v: %v", tc, e)
		}
	}
}
