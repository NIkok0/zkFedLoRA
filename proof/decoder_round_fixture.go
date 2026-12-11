package main

import (
	"bytes"
	"encoding/binary"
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
	return decoderRoundFixtureWithClients(directory, 3)
}

func decoderRoundFixtureWithClients(directory string, count int) error {
	if count < 1 || count > maxRoundClients {
		return fmt.Errorf("fixture client count must be in [1,%d]", maxRoundClients)
	}
	run := hashNative("decoder-round-fixture-run", []byte("three-clients"))
	if count != 3 {
		run = hashNative("decoder-round-fixture-run", lengthBytes(count))
	}
	parent := hashNative("decoder-round-fixture-parent", []byte("genesis"))
	plan := roundPlan{
		Version: decoderRoundVersion, RunID: hexDigest(run), Round: 1,
		ParentState: hexDigest(parent), MinAccepted: min(2, count),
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
	for i := range count {
		id := uint64(7 + 2*i)
		slot := i % decoderSlots
		client := clientDir(clients, id)
		var corpus [decoderSlots][decoderTokens]int
		if i < len(corpora) {
			corpus = extendDecoderCorpus(corpora[i])
		} else {
			for leaf := range corpus {
				seed := hashNative("decoder-round-fixture-corpus", binary.LittleEndian.AppendUint64(nil, id), lengthBytes(leaf))
				for pos := range corpus[leaf] {
					corpus[leaf][pos] = int(seed[pos]) % decoderVocab
				}
			}
		}
		artifact, err := writeDecoderFixture(client, corpus, slot, roundStepContext(run, parent, plan.Round, id))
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
