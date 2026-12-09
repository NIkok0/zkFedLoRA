package main

import (
	"bytes"
	"path/filepath"
	"testing"
)

func TestNextPlanDerivesParentAndInitialAdapter(t *testing.T) {
	fixture := filepath.Join(t.TempDir(), "fixture")
	if err := decoderRoundFixture(fixture); err != nil {
		t.Fatal(err)
	}
	previous, err := readRoundAuthorization(filepath.Join(fixture, "round.json"))
	if err != nil {
		t.Fatal(err)
	}
	adapter := roundAdapter{A: []int64{27100, 20000, -19000, 8000}, B: []int64{16000, -21000, 27000}}
	result := roundResult{
		Version: decoderRoundVersion, RunID: previous.plan.RunID, Round: previous.plan.Round,
		ParentState: previous.plan.ParentState, PlanDigest: hexDigest(previous.digest),
		Adapter: adapter, AdapterDigest: hexDigest(adapter.digest()),
		StateDigest: hexDigest(hashNative("unit-test-state", []byte("previous verified result"))),
	}
	schedule := nextDecoderSchedule{Version: nextDecoderRoundVersion, Round: 2, MinAccepted: 2, Clients: previous.plan.Clients}
	next, err := deriveNextDecoderPlan(previous, result, schedule)
	if err != nil {
		t.Fatal(err)
	}
	if next.plan.ParentState != result.StateDigest || next.plan.InitialAdapter != result.AdapterDigest ||
		next.plan.FrozenBase != previous.plan.FrozenBase || next.plan.RunID != previous.plan.RunID {
		t.Fatalf("wrong inherited plan: %+v", next.plan)
	}
	if bytes.Equal(next.clientPlans[7], previous.clientPlans[7]) {
		t.Fatal("old client authorization reusable")
	}

	out := filepath.Join(t.TempDir(), "next-fixture")
	if err := saveFixtureJSON(filepath.Join(fixture, "result.json"), result); err != nil {
		t.Fatal(err)
	}
	if err := decoderNextFixture(fixture, filepath.Join(fixture, "result.json"), out); err != nil {
		t.Fatal(err)
	}
	for _, client := range next.plan.Clients {
		statement, err := readDecoderStatement(filepath.Join(clientDir(filepath.Join(out, "clients"), client.ID), "statement.bin"))
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(statement.plan(), next.clientPlans[client.ID]) {
			t.Fatalf("round-two fixture for %d has a different starting state", client.ID)
		}
	}
	schedule.Round = 3
	if _, err := deriveNextDecoderPlan(previous, result, schedule); err == nil {
		t.Fatal("round jump accepted")
	}
	schedule.Round = 2
	result.Adapter.A[0]++
	if _, err := deriveNextDecoderPlan(previous, result, schedule); err == nil {
		t.Fatal("inconsistent prior adapter accepted")
	}
}
