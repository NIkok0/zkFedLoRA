package main

import (
	"bytes"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

func TestRoundAverageSignedTies(t *testing.T) {
	for _, test := range []struct{ sum, count, want int64 }{
		{-3, 2, -1}, {-1, 2, 0}, {1, 2, 1}, {3, 2, 2},
		{-8, 3, -3}, {-5, 3, -2}, {5, 3, 2},
		{64 * ((1 << 31) - 1), 64, (1 << 31) - 1}, {-64 * (1 << 31), 64, -(1 << 31)},
	} {
		if got := roundAverage(test.sum, test.count); got != test.want {
			t.Errorf("roundAverage(%d,%d)=%d; want %d", test.sum, test.count, got, test.want)
		}
	}
	a := roundAdapter{[]int64{-5, 4, 7, -1}, []int64{1, -6, 8}}
	b := roundAdapter{[]int64{-4, 5, -3, 0}, []int64{-2, 3, 9}}
	digest := a.digest()
	aggregate := averageAdapters([]roundAdapter{a, b})
	if !slices.Equal(aggregate.A, []int64{-4, 5, 2, 0}) ||
		!slices.Equal(aggregate.B, []int64{0, -1, 9}) ||
		a.digest() != digest {
		t.Fatalf("invalid aggregation or mutation of input: %+v", aggregate)
	}
}

func TestRoundPlanUsesAuthorizedModelAndContext(t *testing.T) {
	directory := filepath.Join(t.TempDir(), "fixture")
	if err := decoderRoundFixture(directory); err != nil {
		t.Fatal(err)
	}
	rawPlan := filepath.Join(directory, "round.json")
	var plan roundPlan
	if err := readRoundJSON(rawPlan, maxRoundJSON, &plan); err != nil {
		t.Fatal(err)
	}
	first, err := authorizeRound(plan)
	if err != nil {
		t.Fatal(err)
	}
	for _, client := range plan.Clients {
		statement, err := readDecoderStatement(filepath.Join(clientDir(filepath.Join(directory, "clients"), client.ID), "statement.bin"))
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(statement.plan(), first.clientPlans[client.ID]) {
			t.Fatalf("client %d authorization differs from the proving statement", client.ID)
		}
		var adapter roundAdapter
		if err := readRoundJSON(filepath.Join(clientDir(filepath.Join(directory, "clients"), client.ID), "adapter.json"), 2048, &adapter); err != nil {
			t.Fatal(err)
		}
		digest := adapter.digest()
		if !adapter.valid() || !bytes.Equal(digest[:], statement.Step[len(statement.Step)-32:]) {
			t.Fatal("fixture adapter disagrees with proved update")
		}
	}
	slices.Reverse(plan.Clients)
	reordered, err := authorizeRound(plan)
	if err != nil || first.digest != reordered.digest {
		t.Fatalf("reordering changed plan commitment: %v", err)
	}
	plan.Round++
	replay, err := authorizeRound(plan)
	if err != nil || bytes.Equal(replay.clientPlans[7], first.clientPlans[7]) {
		t.Fatal("round replay did not change authorization")
	}
	plan.Clients = append(plan.Clients, plan.Clients[0])
	if _, err := authorizeRound(plan); err == nil {
		t.Fatal("duplicate client accepted")
	}
}

func TestRoundArtifactValidation(t *testing.T) {
	directory := t.TempDir()
	path := filepath.Join(directory, "adapter.json")
	raw := []byte("{\"a\":[2147483648,0,0,0],\"b\":[0,0,0]}")
	if err := os.WriteFile(path, raw, 0600); err != nil {
		t.Fatal(err)
	}
	var a roundAdapter
	if err := readRoundJSON(path, 2048, &a); err != nil {
		t.Fatal(err)
	}
	if a.valid() {
		t.Fatal("accepted an out-of-range Q16 adapter")
	}
	if err := os.WriteFile(path, append(raw, '{', '}'), 0600); err != nil {
		t.Fatal(err)
	}
	if err := readRoundJSON(path, 2048, &a); err == nil {
		t.Fatal("accepted an appended JSON document")
	}
}
