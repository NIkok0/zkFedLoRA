//go:build zkfed_width64 && zkfed_packed_statement && (zkfed_rank5 || zkfed_rank6)

package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"testing"
	"time"

	"github.com/consensys/gnark/backend/groth16"
	bn "github.com/consensys/gnark/backend/groth16/bn254"
	"github.com/consensys/gnark/frontend"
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
	arms := map[string]*rangeArm{}
	pins := map[string]string{}
	send := func(v any) {
		raw, e := json.Marshal(v)
		activationMust(t, e)
		fmt.Printf("ONLINE %s\n", raw)
	}
	for _, name := range []string{"private", "private_joint"} {
		a := &rangeArm{mode: name, private: true, fused: name == "private_joint"}
		a.setup(t)
		var buf bytes.Buffer
		_, e := a.vk.WriteTo(&buf)
		activationMust(t, e)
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
		activationMust(t, e)
		salt, e := decodeField(req.Salt)
		activationMust(t, e)
		commit, e := sketchCommitment(req.X, req.Tail, salt)
		activationMust(t, e)
		if req.Mode == "register" {
			send(map[string]string{"commit": fieldHex(commit)})
			continue
		}
		a, ok := arms[req.Mode]
		if !ok || len(req.Witness.Clients) != 4 {
			t.Fatal("request shape")
		}
		expected, e := decodeField(req.Expected)
		activationMust(t, e)
		w := req.Witness
		if !w.Candidate.validAtRank(rank) {
			t.Fatal("candidate range")
		}
		plan := aggregationErrorPlan{Version: aggregationErrorVersion, RoundState: req.State, MaxSquaredResidual: "1180591620717411", CandidateDigest: hexDigest(w.Candidate.digest())}
		for i, x := range w.Clients {
			if !x.validAtRank(rank) {
				t.Fatal("factor range")
			}
			plan.Clients = append(plan.Clients, aggregationErrorClient{uint64(7 + 2*i), hexDigest(x.digest()), 1})
		}
		base, e := plan.assignment()
		activationMust(t, e)
		pub, e := frontend.NewWitness(&committedActivation{Base: base, Digest: expected}, curve.ScalarField(), frontend.PublicOnly())
		activationMust(t, e)
		for i, x := range w.Clients {
			activationMust(t, fillAggregationFactors(base.Clients[i].A[:], base.Clients[i].B[:], x, rank))
		}
		activationMust(t, fillAggregationFactors(base.Candidate.A, base.Candidate.B, w.Candidate, rank))
		c := committedActivation{Base: base, Salt: salt, Digest: commit, Tail: req.Tail, BatchFactors: a.fused}
		for i, x := range req.X {
			c.X[i] = x
		}
		full, e := frontend.NewWitness(&c, curve.ScalarField())
		activationMust(t, e)
		start := time.Now()
		proof, e := groth16.Prove(a.cs, a.pk, full)
		activationMust(t, e)
		gen := time.Since(start).Seconds() * 1000
		var buf bytes.Buffer
		_, e = proof.WriteTo(&buf)
		activationMust(t, e)
		size := buf.Len()
		hash := fmt.Sprintf("%x", sha256.Sum256(buf.Bytes()))
		received := groth16.NewProof(curve)
		_, e = received.ReadFrom(&buf)
		activationMust(t, e)
		start = time.Now()
		e = groth16.Verify(received, a.vk, pub)
		verify := time.Since(start).Seconds() * 1000
		send(map[string]any{"ok": e == nil, "state": req.State, "vk": pins[req.Mode], "proof": hash, "size": size, "gen": gen, "verify": verify})
	}
}
