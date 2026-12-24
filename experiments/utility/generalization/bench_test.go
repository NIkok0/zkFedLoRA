//go:build zkfed_packed_statement && (zkfed_width64 || zkfed_width128 || zkfed_width256 || zkfed_width512)

package main

import (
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

func fixture326(t *testing.T, n, r, j int) committedActivation {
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

func TestCapacity326(t *testing.T) {
	path := os.Getenv("OUT326")
	if path == "" {
		t.Skip()
	}
	n, e := strconv.Atoi(os.Getenv("N326"))
	scaleMust(t, e)
	var ranks []int
	scaleMust(t, json.Unmarshal([]byte(os.Getenv("R326")), &ranks))
	b, e := newAggregationErrorCircuit(n, rank)
	scaleMust(t, e)
	start := time.Now()
	cs, e := frontend.Compile(curve.ScalarField(), r1cs.NewBuilder, &committedActivation{Base: b, BatchFactors: true})
	scaleMust(t, e)
	row := map[string]any{"width": inputWidth, "clients": n, "capacity": rank, "constraints": cs.GetNbConstraints(), "compile": time.Since(start).Seconds()}
	if os.Getenv("RUN326") == "1" {
		start = time.Now()
		pk, vk, e := groth16.Setup(cs)
		scaleMust(t, e)
		row["setup"] = time.Since(start).Seconds()
		row["domain"] = pk.(*bn.ProvingKey).Domain.Cardinality
		var times []map[string]any
		for j := -1; j < 2; j++ {
			for _, r := range ranks {
				if r > rank || j < 0 && r != rank {
					continue
				}
				a := fixture326(t, n, r, 100+j*20+r)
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
				times = append(times, map[string]any{"rank": r, "trial": j, "prove": gen, "verify": time.Since(start).Seconds(), "ok": true})
			}
		}
		row["trials"] = times
	}
	data, e := json.Marshal(row)
	scaleMust(t, e)
	scaleMust(t, os.WriteFile(path+".tmp", append(data, 10), 0600))
	scaleMust(t, os.Rename(path+".tmp", path))
}
