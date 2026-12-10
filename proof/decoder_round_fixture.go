package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
)

func saveFixtureJSON(path string, value any) error {
	raw, err := json.MarshalIndent(value, "", "  ")
	if err != nil {
		return err
	}
	return save(path, bytes.NewReader(append(raw, '\n')))
}

func decoderRoundFixture(directory string) error {
	run := hashNative("decoder-round-fixture-run", []byte("three-clients"))
	parent := hashNative("decoder-round-fixture-parent", []byte("genesis"))
	plan := roundPlan{
		Version: decoderRoundVersion, RunID: hexDigest(run), Round: 1,
		ParentState: hexDigest(parent), MinAccepted: 2,
	}
	corpora := [3][decoderSlots][3]int{
		{{0, 1, 2}, {1, 2, 3}, {2, 0, 1}, {3, 1, 0}},
		{{3, 0, 2}, {2, 2, 1}, {0, 3, 1}, {3, 1, 2}},
		{{1, 1, 0}, {0, 2, 1}, {3, 3, 3}, {2, 1, 2}},
	}
	if err := os.Mkdir(directory, 0700); err != nil {
		return err
	}
	clients := filepath.Join(directory, "clients")
	if err := os.Mkdir(clients, 0700); err != nil {
		return err
	}
	for i, id := range []uint64{7, 9, 11} {
		slot := i
		client := clientDir(clients, id)
		artifact, err := writeDecoderFixture(client, extendDecoderCorpus(corpora[i]), slot, roundStepContext(run, parent, plan.Round, id))
		if err != nil {
			return err
		}
		step := artifact.statement.Step
		header := len(statementPrefix) + contextSize
		base, initial := fmt.Sprintf("%x", step[header+32:header+64]), fmt.Sprintf("%x", step[header+64:header+96])
		if i == 0 {
			plan.FrozenBase, plan.InitialAdapter = base, initial
		} else if base != plan.FrozenBase || initial != plan.InitialAdapter {
			return fmt.Errorf("round fixtures disagree on model snapshot")
		}
		plan.Clients = append(plan.Clients, roundClient{id, fieldHex(artifact.statement.Root), slot})
		if err := saveFixtureJSON(filepath.Join(client, "adapter.json"), roundAdapter{artifact.input.FinalA, artifact.input.FinalB}); err != nil {
			return err
		}
	}
	return saveFixtureJSON(filepath.Join(directory, "round.json"), plan)
}
