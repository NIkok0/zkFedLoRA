//go:build zkfed_width64 && zkfed_rank5 && zkfed_packed_statement

package main

import (
	"encoding/json"
	"fmt"
	"os"
	"testing"
	"time"

	"github.com/consensys/gnark/backend/groth16"
)

func rankPlans2104(t *testing.T) {
	for i := 0; i < 15; i++ {
		name := fmt.Sprintf("%d-v_proj-%d", 2+i/5, i%5)
		var w aggregationErrorWitness
		var m struct {
			Radius  uint64
			Context string
		}
		must295(t, readRoundJSON(name+".private", 1<<20, &w))
		must295(t, readRoundJSON(name+".meta", 4096, &m))
		if m.Radius > radius295 || len(w.Clients) != 4 {
			t.Fatal("invalid metadata")
		}
		p := aggregationErrorPlan{Version: aggregationErrorVersion, RoundState: m.Context,
			MaxSquaredResidual: fmt.Sprint(m.Radius * m.Radius), CandidateDigest: hexDigest(w.Candidate.digestAtRank(rank))}
		base, weight := 4*(i%5), 1
		if i%5 == 4 {
			base, weight = 0, 4
		}
		for j, x := range w.Clients {
			p.Clients = append(p.Clients, aggregationErrorClient{uint64(base + j + 1), hexDigest(x.digestAtRank(rank)), uint64(weight)})
		}
		raw, e := json.Marshal(p)
		must295(t, e)
		must295(t, os.WriteFile(name+".plan", raw, 0600))
	}
}

func TestRankVerify2104(t *testing.T) {
	if os.Getenv("VERIFY2104") != "1" {
		t.Skip("offline")
	}
	ranks := []int{4, 5, 8}
	keys := make([]groth16.VerifyingKey, 3)
	packets := make([][3]packet2101, 3)
	for i, r := range ranks {
		k := groth16.NewVerifyingKey(outer292)
		must295(t, load(fmt.Sprintf("%d/key3.vk", r), k))
		keys[i] = k
		for j := 0; j < 3; j++ {
			p := packetFrom2101(t, fmt.Sprintf("%d/rep%d", r, j))
			if j > 0 && p.header != packets[i][0].header {
				t.Fatal("header mismatch")
			}
			must295(t, p.verify(k))
			packets[i][j] = p
		}
	}
	for i, r := range ranks {
		p := packets[i][0]
		if p.verify(keys[(i+1)%3]) == nil {
			t.Fatal("wrong key")
		}
		p.header = packets[(i+1)%3][0].header
		if p.verify(keys[i]) == nil {
			t.Fatal("wrong header")
		}
		fmt.Println("rejected", r, "key and header")
	}
	for j := 0; j < 30; j++ {
		for k := range ranks {
			i := (k + j) % 3
			p := packets[i][j%3]
			start := time.Now()
			err := p.verify(keys[i])
			elapsed := time.Since(start)
			must295(t, err)
			fmt.Println("verify", ranks[i], j, elapsed.Nanoseconds())
		}
	}
}
