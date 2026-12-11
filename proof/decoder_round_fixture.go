package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"

	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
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
	return decoderRoundFixtureWithSteps(directory, count, 0)
}

func decoderRoundFixtureWithSteps(directory string, count, steps int) error {
	if count < 1 || count > maxRoundClients {
		return fmt.Errorf("fixture client count must be in [1,%d]", maxRoundClients)
	}
	if steps < 0 || steps > maxLocalSteps {
		return fmt.Errorf("fixture local step count must be in [0,%d]", maxLocalSteps)
	}
	run := hashNative("decoder-round-fixture-run", []byte("three-clients"))
	if steps > 1 {
		run = hashNative("decoder-round-fixture-run", lengthBytes(count), lengthBytes(steps))
	} else if count != 3 {
		run = hashNative("decoder-round-fixture-run", lengthBytes(count))
	}
	parent := hashNative("decoder-round-fixture-parent", []byte("genesis"))
	plan := roundPlan{
		Version: decoderRoundVersion, RunID: hexDigest(run), Round: 1,
		ParentState: hexDigest(parent), MinAccepted: min(2, count), LocalSteps: steps,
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
		root, membership, err := registerDecoder(corpus, slot)
		if err != nil {
			return err
		}
		artifact, err := writeLocalStepFixtures(client, root, membership, slot,
			roundStepContext(run, parent, plan.Round, id), demoBase(), demoInitialAdapter(), steps)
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
	}
	return saveFixtureJSON(filepath.Join(directory, "round.json"), plan)
}

func writeLocalStepFixtures(directory string, root fr.Element, membership decoderMembership, slot int,
	context []byte, base []int64, initial roundAdapter, steps int,
) (decoderFixtureArtifacts, error) {
	var first decoderFixtureArtifacts
	if steps > 1 {
		if err := os.Mkdir(directory, 0700); err != nil {
			return first, err
		}
	}
	context = bytes.Clone(context)
	for step := range max(1, steps) {
		binary.LittleEndian.PutUint64(context[localStepContextOffset:], uint64(step))
		path := localStepDir(directory, step, steps)
		artifact, err := writeDecoderStepFixture(path, root, membership, slot, context, base, initial)
		if err != nil {
			return first, err
		}
		if step == 0 {
			first = artifact
		}
		initial = roundAdapter{artifact.input.FinalA, artifact.input.FinalB}
		if err := saveFixtureJSON(filepath.Join(path, "adapter.json"), initial); err != nil {
			return first, err
		}
	}
	return first, nil
}
