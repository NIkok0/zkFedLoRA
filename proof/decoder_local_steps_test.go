package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestLocalChainRejectsIndividuallyValidWrongPredecessor(t *testing.T) {
	if !packedStatementTensors || inputWidth != 3 || batch != 2 {
		t.Skip("small cryptographic integration configuration")
	}
	t.Setenv("ZKFED_DECODER_MATRIX", "low-rank-batched")
	temp := t.TempDir()
	fixture, keys := filepath.Join(temp, "fixture"), filepath.Join(temp, "keys")
	if err := decoderRoundFixtureWithSteps(fixture, 1, 2); err != nil {
		t.Fatal(err)
	}
	if err := setupDecoder(keys, "linked", nil); err != nil {
		t.Fatal(err)
	}
	client := clientDir(filepath.Join(fixture, "clients"), 7)
	first, second := localStepDir(client, 0, 2), localStepDir(client, 1, 2)
	var previous roundAdapter
	if err := readRoundJSON(filepath.Join(first, "adapter.json"), maxRoundAdapterJSON, &previous); err != nil {
		t.Fatal(err)
	}
	previous.A[0]++
	s, err := readDecoderStatement(filepath.Join(second, "statement.bin"))
	if err != nil {
		t.Fatal(err)
	}
	membership, err := readDecoderMembership(filepath.Join(second, "membership.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(second, filepath.Join(client, "original-step-1")); err != nil {
		t.Fatal(err)
	}
	context := s.Step[len(statementPrefix) : len(statementPrefix)+contextSize]
	alternate, err := writeDecoderStepFixture(second, s.Root, membership, int(s.Slot), context, demoBase(), previous)
	if err != nil {
		t.Fatal(err)
	}
	if err := saveFixtureJSON(filepath.Join(second, "adapter.json"), roundAdapter{alternate.input.FinalA, alternate.input.FinalB}); err != nil {
		t.Fatal(err)
	}
	vk := filepath.Join(keys, "vk.bin")
	for _, dir := range []string{first, second} {
		statement, bundle := filepath.Join(dir, "statement.bin"), filepath.Join(dir, "decoder.bin")
		if err := proveDecoder(keys, statement, filepath.Join(dir, "witness.json"), filepath.Join(dir, "membership.json"), bundle); err != nil {
			t.Fatal(err)
		}
		if err := verifyDecoder(vk, filepath.Join(dir, "plan.bin"), statement, bundle); err != nil {
			t.Fatalf("the independently valid proof was rejected: %v", err)
		}
	}
	if _, err := collectRound(vk, filepath.Join(fixture, "round.json"), filepath.Join(fixture, "clients")); err == nil ||
		!strings.Contains(err.Error(), "local_step_1_unauthorized_statement") {
		t.Fatalf("mismatched predecessor error = %v", err)
	}
}
