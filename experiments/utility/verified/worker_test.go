//go:build zkfed_packed_statement && ((zkfed_rank9 && zkfed_width64) || (zkfed_rank2 && (zkfed_width64 || zkfed_width128 || zkfed_width256)))

package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"github.com/consensys/gnark/backend/groth16"
	bn "github.com/consensys/gnark/backend/groth16/bn254"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
	"io"
	"os"
	"strconv"
	"testing"
	"time"
)

type request333 struct {
	State, Salt, Expected string
	X                     []int64
	Tail                  int64
	Witness               aggregationErrorWitness
	Plan                  aggregationErrorPlan
	Proof, Key            []byte
}

func validReplayShape(n int) bool {
	return (rank == 9 && (n == 4 || n == 11)) || (rank == 2 && n == 2)
}

// Use the circuit's native encoding for every ordered, capacity-padded factor.
// The local replay process never receives a proof or a stored plan.
func factorPlan333(t *testing.T, state string, w aggregationErrorWitness) aggregationErrorPlan {
	t.Helper()
	n := len(w.Clients)
	if !validReplayShape(n) || !w.Candidate.validAtRank(rank) {
		t.Fatal("invalid factor shape or candidate")
	}
	plan := aggregationErrorPlan{Version: aggregationErrorVersion, RoundState: state,
		MaxSquaredResidual: activationLimit(n).String(), CandidateDigest: hexDigest(w.Candidate.digest())}
	for i, x := range w.Clients {
		if !x.validAtRank(rank) {
			t.Fatal("invalid client factors")
		}
		plan.Clients = append(plan.Clients, aggregationErrorClient{uint64(7 + 2*i), hexDigest(x.digest()), 1})
	}
	return plan
}

func TestLoop333(t *testing.T) {
	if os.Getenv("LOOP333") == "" {
		t.Skip()
	}
	send := func(row any) { b, e := json.Marshal(row); scaleMust(t, e); fmt.Println("P333", string(b)) }
	dec := json.NewDecoder(os.Stdin)
	dec.DisallowUnknownFields()
	if os.Getenv("LOOP333") == "replay" {
		for {
			var q request333
			err := dec.Decode(&q)
			if err == io.EOF {
				return
			}
			scaleMust(t, err)
			send(factorPlan333(t, q.State, q.Witness))
		}
	}
	n, e := strconv.Atoi(os.Getenv("LOOP333"))
	scaleMust(t, e)
	var vk groth16.VerifyingKey
	var p groth16Prover
	if n != 0 {
		if !validReplayShape(n) {
			t.Fatal("clients")
		}
		dense := n == 11 || (rank == 2 && os.Getenv("DENSE334") == "1")
		b, e := newAggregationErrorCircuit(n, rank)
		scaleMust(t, e)
		start := time.Now()
		p.cs, e = frontend.Compile(curve.ScalarField(), r1cs.NewBuilder, &committedActivation{Base: b, Dense: dense, BatchFactors: true})
		scaleMust(t, e)
		compile := time.Since(start).Seconds()
		start = time.Now()
		p.pk, vk, e = groth16.Setup(p.cs)
		scaleMust(t, e)
		setup := time.Since(start).Seconds()
		var key bytes.Buffer
		_, e = vk.WriteTo(&key)
		scaleMust(t, e)
		send(map[string]any{"clients": n, "capacity": rank, "dense": dense, "constraints": p.cs.GetNbConstraints(), "domain": p.pk.(*bn.ProvingKey).Domain.Cardinality, "compile": compile, "setup": setup, "key": key.Bytes()})
	}
	for {
		var q request333
		e = dec.Decode(&q)
		if e == io.EOF {
			return
		}
		scaleMust(t, e)
		plan := q.Plan
		gen := 0.0
		if n == 0 {
			vk = groth16.NewVerifyingKey(curve)
			buf := bytes.NewReader(q.Key)
			_, e = vk.ReadFrom(buf)
			scaleMust(t, e)
			if buf.Len() != 0 || plan.RoundState != q.State || plan.MaxSquaredResidual != activationLimit(len(plan.Clients)).String() {
				t.Fatal("public statement")
			}
			for i, c := range plan.Clients {
				if c.Weight != 1 || c.ID != uint64(7+2*i) {
					t.Fatal("client order")
				}
			}
		} else {
			salt, e := decodeField(q.Salt)
			scaleMust(t, e)
			commit, e := sketchCommitment(q.X, q.Tail, salt)
			scaleMust(t, e)
			if q.State == "" {
				send(map[string]string{"commit": fieldHex(commit)})
				continue
			}
			if q.Expected != fieldHex(commit) {
				t.Fatal("unexpected commitment")
			}
			w := q.Witness
			if len(w.Clients) != n {
				t.Fatal("shape")
			}
			plan = factorPlan333(t, q.State, w)
			base, e := plan.assignment()
			scaleMust(t, e)
			for i, x := range w.Clients {
				scaleMust(t, fillAggregationFactors(base.Clients[i].A[:], base.Clients[i].B[:], x, rank))
			}
			scaleMust(t, fillAggregationFactors(base.Candidate.A, base.Candidate.B, w.Candidate, rank))
			a := committedActivation{Base: base, Salt: salt, Digest: commit, Tail: q.Tail, BatchFactors: true}
			for i, x := range q.X {
				a.X[i] = x
			}
			full, e := frontend.NewWitness(&a, curve.ScalarField())
			scaleMust(t, e)
			start := time.Now()
			proof, e := groth16.Prove(p.cs, p.pk, full)
			scaleMust(t, e)
			gen = time.Since(start).Seconds() * 1000
			var out bytes.Buffer
			_, e = proof.WriteTo(&out)
			scaleMust(t, e)
			q.Proof = out.Bytes()
		}
		proof := groth16.NewProof(curve)
		buf := bytes.NewReader(q.Proof)
		_, e = proof.ReadFrom(buf)
		scaleMust(t, e)
		if buf.Len() != 0 {
			t.Fatal("trailing proof bytes")
		}
		expected, e := decodeField(q.Expected)
		scaleMust(t, e)
		base, e := plan.assignment()
		scaleMust(t, e)
		pub, e := frontend.NewWitness(&committedActivation{Base: base, Digest: expected}, curve.ScalarField(), frontend.PublicOnly())
		scaleMust(t, e)
		start := time.Now()
		e = groth16.Verify(proof, vk, pub)
		scaleMust(t, e)
		verify := time.Since(start).Seconds() * 1000
		var public bytes.Buffer
		_, e = pub.WriteTo(&public)
		scaleMust(t, e)
		wrong := plan
		wrong.RoundState = fmt.Sprintf("%064x", 1)
		other, e := wrong.assignment()
		scaleMust(t, e)
		bad, e := frontend.NewWitness(&committedActivation{Base: other, Digest: expected}, curve.ScalarField(), frontend.PublicOnly())
		scaleMust(t, e)
		if groth16.Verify(proof, vk, bad) == nil {
			t.Fatal("wrong state accepted")
		}
		changed := expected
		changed.SetZero()
		bad, e = frontend.NewWitness(&committedActivation{Base: base, Digest: changed}, curve.ScalarField(), frontend.PublicOnly())
		scaleMust(t, e)
		if groth16.Verify(proof, vk, bad) == nil {
			t.Fatal("wrong sketch accepted")
		}
		send(map[string]any{"ok": true, "state": q.State, "gen_ms": gen, "verify_ms": verify, "plan": plan, "public_bytes": public.Len(), "proof": q.Proof, "digest": fmt.Sprintf("%x", sha256.Sum256(q.Proof))})
	}
}
