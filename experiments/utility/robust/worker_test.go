//go:build zkfed_packed_statement && (zkfed_width64 || zkfed_width128 || zkfed_width256 || zkfed_width512)

package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	"github.com/consensys/gnark/backend/groth16"
	bn "github.com/consensys/gnark/backend/groth16/bn254"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
	"os"
	"strconv"
	"testing"
	"time"
)

func fixture327(t *testing.T, n, r, j int) committedActivation {
	draw := func(delta int64) roundAdapter {
		a := roundAdapter{A: make([]int64, rank*inputWidth), B: make([]int64, rank*inputWidth)}
		for i := 0; i < r; i++ {
			a.A[i*inputWidth+i] = 4096
			a.B[i*rank+i] = 4096
		}
		a.B[0] += delta
		return a
	}
	target := draw(512)
	plan := aggregationErrorPlan{Version: aggregationErrorVersion, RoundState: fmt.Sprintf("%064x", j+1), CandidateDigest: hexDigest(target.digest()), MaxSquaredResidual: activationLimit(n).String()}
	for i := 0; i < n; i++ {
		plan.Clients = append(plan.Clients, aggregationErrorClient{uint64(i + 1), hexDigest(draw(0).digest()), 1})
	}
	b, e := plan.assignment()
	scaleMust(t, e)
	for i := range b.Clients {
		scaleMust(t, fillAggregationFactors(b.Clients[i].A[:], b.Clients[i].B[:], draw(0), rank))
	}
	scaleMust(t, fillAggregationFactors(b.Candidate.A, b.Candidate.B, target, rank))
	salt := fr.NewElement(uint64(j + 1))
	c := committedActivation{Base: b, Salt: salt, Tail: 1 << 47}
	x := make([]int64, len(c.X))
	x[0] = 1 << 24
	for i, v := range x {
		c.X[i] = v
	}
	c.Digest, e = sketchCommitment(x, 1<<47, salt)
	scaleMust(t, e)
	return c
}

func TestResident327(t *testing.T) {
	if os.Getenv("CLIENTS327") == "" {
		t.Skip()
	}
	n, e := strconv.Atoi(os.Getenv("CLIENTS327"))
	scaleMust(t, e)
	b, e := newAggregationErrorCircuit(n, rank)
	scaleMust(t, e)
	start := time.Now()
	cs, e := frontend.Compile(curve.ScalarField(), r1cs.NewBuilder, &committedActivation{Base: b, BatchFactors: true})
	scaleMust(t, e)
	row := map[string]any{"w": inputWidth, "n": n, "c": rank, "C": cs.GetNbConstraints(), "compile": time.Since(start).Seconds()}
	send := func(x any) { v, e := json.Marshal(x); scaleMust(t, e); fmt.Println("ROW", string(v)) }
	if os.Getenv("SCAN327") == "1" {
		send(row)
		return
	}
	start = time.Now()
	pk, vk, e := groth16.Setup(cs)
	scaleMust(t, e)
	row["setup"] = time.Since(start).Seconds()
	row["D"] = pk.(*bn.ProvingKey).Domain.Cardinality
	send(row)
	sc := bufio.NewScanner(os.Stdin)
	for sc.Scan() {
		var j, r int
		_, e = fmt.Sscan(sc.Text(), &j, &r)
		scaleMust(t, e)
		if r < 1 || r > rank {
			t.Fatal("rank")
		}
		a := fixture327(t, n, r, 32700+j*20+r)
		full, e := frontend.NewWitness(&a, curve.ScalarField())
		scaleMust(t, e)
		pub, e := full.Public()
		scaleMust(t, e)
		start = time.Now()
		proof, e := groth16.Prove(cs, pk, full)
		scaleMust(t, e)
		gen := time.Since(start).Seconds()
		start = time.Now()
		scaleMust(t, groth16.Verify(proof, vk, pub))
		send(map[string]any{"trial": j, "r": r, "c": rank, "prove": gen, "verify": time.Since(start).Seconds(), "ok": true})
	}
	scaleMust(t, sc.Err())
}
