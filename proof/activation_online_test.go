//go:build zkfed_width64 && zkfed_packed_statement && (zkfed_rank5 || zkfed_rank6 || zkfed_rank8)

package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"strconv"
	"testing"
	"time"

	"github.com/consensys/gnark/backend/groth16"
	bn "github.com/consensys/gnark/backend/groth16/bn254"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
)

// Local benchmark protocol. The calibration and aggregation authorities,
// prover and verifier run in one process. No private keys or openings in logs.
type onlineRequest struct {
	Mode, State, Salt, Expected string
	X                           []int64
	Tail                        int64
	Witness                     aggregationErrorWitness
}

func TestOnlineWorker(t *testing.T) {
	if os.Getenv("ONLINE_WORKER") != "1" {
		t.Skip("local IPC benchmark")
	}
	type arm struct {
		groth16Prover
		vk    groth16.VerifyingKey
		fused bool
	}
	arms := map[string]*arm{}
	n := 4
	modes := []string{"private", "private_joint"}
	live := os.Getenv("LIVE_CLIENTS") != ""
	if live {
		var err error
		n, err = strconv.Atoi(os.Getenv("LIVE_CLIENTS"))
		scaleMust(t, err)
		modes = []string{"dense", "shared"}
	}
	pins := map[string]string{}
	send := func(v any) {
		raw, e := json.Marshal(v)
		scaleMust(t, e)
		fmt.Printf("ONLINE %s\n", raw)
	}
	for _, name := range modes {
		a := &arm{fused: name != "private"}
		b, err := newAggregationErrorCircuit(n, rank)
		scaleMust(t, err)
		template := &committedActivation{Base: b, Dense: name == "dense", BatchFactors: a.fused}
		a.cs, err = frontend.Compile(curve.ScalarField(), r1cs.NewBuilder, template)
		scaleMust(t, err)
		a.pk, a.vk, err = groth16.Setup(a.cs)
		scaleMust(t, err)
		var buf bytes.Buffer
		_, e := a.vk.WriteTo(&buf)
		scaleMust(t, e)
		pins[name] = fmt.Sprintf("%x", sha256.Sum256(buf.Bytes()))
		arms[name] = a
		send(map[string]any{"mode": name, "rank": rank, "vk": pins[name], "constraints": a.cs.GetNbConstraints(), "domain": a.pk.(*bn.ProvingKey).Domain.Cardinality})
	}
	dec := json.NewDecoder(os.Stdin)
	dec.DisallowUnknownFields()
	for {
		var req onlineRequest
		e := dec.Decode(&req)
		if e == io.EOF {
			return
		}
		scaleMust(t, e)
		salt, e := decodeField(req.Salt)
		scaleMust(t, e)
		commit, e := sketchCommitment(req.X, req.Tail, salt)
		scaleMust(t, e)
		if req.Mode == "register" {
			send(map[string]string{"commit": fieldHex(commit)})
			continue
		}
		a, ok := arms[req.Mode]
		if !ok || len(req.Witness.Clients) != n {
			t.Fatal("request shape")
		}
		expected, e := decodeField(req.Expected)
		scaleMust(t, e)
		w := req.Witness
		if !w.Candidate.validAtRank(rank) {
			t.Fatal("candidate range")
		}
		plan := aggregationErrorPlan{Version: aggregationErrorVersion, RoundState: req.State, MaxSquaredResidual: activationLimit(n).String(), CandidateDigest: hexDigest(w.Candidate.digest())}
		for i, x := range w.Clients {
			if !x.validAtRank(rank) {
				t.Fatal("factor range")
			}
			plan.Clients = append(plan.Clients, aggregationErrorClient{uint64(7 + 2*i), hexDigest(x.digest()), 1})
		}
		base, e := plan.assignment()
		scaleMust(t, e)
		pub, e := frontend.NewWitness(&committedActivation{Base: base, Digest: expected}, curve.ScalarField(), frontend.PublicOnly())
		scaleMust(t, e)
		for i, x := range w.Clients {
			scaleMust(t, fillAggregationFactors(base.Clients[i].A[:], base.Clients[i].B[:], x, rank))
		}
		scaleMust(t, fillAggregationFactors(base.Candidate.A, base.Candidate.B, w.Candidate, rank))
		c := committedActivation{Base: base, Salt: salt, Digest: commit, Tail: req.Tail, BatchFactors: a.fused}
		for i, x := range req.X {
			c.X[i] = x
		}
		full, e := frontend.NewWitness(&c, curve.ScalarField())
		scaleMust(t, e)
		start := time.Now()
		proof, e := groth16.Prove(a.cs, a.pk, full)
		scaleMust(t, e)
		gen := time.Since(start).Seconds() * 1000
		var buf bytes.Buffer
		_, e = proof.WriteTo(&buf)
		scaleMust(t, e)
		size := buf.Len()
		hash := fmt.Sprintf("%x", sha256.Sum256(buf.Bytes()))
		received := groth16.NewProof(curve)
		_, e = received.ReadFrom(&buf)
		scaleMust(t, e)
		start = time.Now()
		e = groth16.Verify(received, a.vk, pub)
		verify := time.Since(start).Seconds() * 1000
		var public bytes.Buffer
		if live {
			_, err := pub.WriteTo(&public)
			scaleMust(t, err)
			// Rebuild the public authorization for a different chain state.
			plan.RoundState = fmt.Sprintf("%064x", 1)
			other, err := plan.assignment()
			scaleMust(t, err)
			changed, err := frontend.NewWitness(&committedActivation{Base: other, Digest: expected}, curve.ScalarField(), frontend.PublicOnly())
			scaleMust(t, err)
			if groth16.Verify(received, a.vk, changed) == nil {
				t.Fatal("wrong state accepted")
			}
			for mode, v := range arms {
				if mode != req.Mode && groth16.Verify(received, v.vk, pub) == nil {
					t.Fatal("wrong key accepted")
				}
			}
		}
		send(map[string]any{"public_bytes": public.Len(), "ok": e == nil, "state": req.State, "vk": pins[req.Mode], "proof": hash, "size": size, "gen": gen, "verify": verify})
	}
}
