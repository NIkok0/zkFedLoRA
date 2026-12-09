package main

import (
	"fmt"
	"os"
	"path/filepath"
)

// The fixture reuses local enrollment openings from the previous demo round.
// Public next-round authorization is generated separately by plan-next-decoder-round.
func decoderNextFixture(previousDirectory, previousResultPath, output string) error {
	previous, err := readRoundAuthorization(filepath.Join(previousDirectory, "round.json"))
	if err != nil {
		return err
	}
	var result roundResult
	if err := readRoundJSON(previousResultPath, maxRoundJSON, &result); err != nil {
		return err
	}
	schedule := nextDecoderSchedule{
		Version: nextDecoderRoundVersion, Round: previous.plan.Round + 1,
		MinAccepted: previous.plan.MinAccepted, Clients: previous.plan.Clients,
	}
	next, err := deriveNextDecoderPlan(previous, result, schedule)
	if err != nil {
		return err
	}

	base := demoBase()
	baseDigest := hashNative("base-projection", encodeSignedTensor(base, inputWidth, outputWidth))
	if next.plan.FrozenBase != hexDigest(baseDigest) {
		return fmt.Errorf("previous round does not use the demo frozen base")
	}
	run, err := canonicalDigest(next.plan.RunID)
	if err != nil {
		return err
	}
	parent, err := canonicalDigest(next.plan.ParentState)
	if err != nil {
		return err
	}
	if err := os.Mkdir(output, 0700); err != nil {
		return err
	}
	clients := filepath.Join(output, "clients")
	if err := os.Mkdir(clients, 0700); err != nil {
		return err
	}
	for _, client := range next.plan.Clients {
		previousFixture := clientDir(filepath.Join(previousDirectory, "clients"), client.ID)
		membership, err := readDecoderMembership(filepath.Join(previousFixture, "membership.json"))
		if err != nil {
			return err
		}
		root, err := decodeField(client.DatasetRoot)
		if err != nil {
			return err
		}
		directory := clientDir(clients, client.ID)
		artifact, err := writeDecoderStepFixture(directory, root, membership, client.Slot,
			roundStepContext(run, parent, next.plan.Round, client.ID), base, result.Adapter)
		if err != nil {
			return err
		}
		if err := saveFixtureJSON(filepath.Join(directory, "adapter.json"), roundAdapter{artifact.input.FinalA, artifact.input.FinalB}); err != nil {
			return err
		}
	}
	if err := saveFixtureJSON(filepath.Join(output, "schedule.json"), schedule); err != nil {
		return err
	}
	return saveFixtureJSON(filepath.Join(output, "chain-schedule.json"), decoderChainSchedule{
		Version: decoderChainVersion, Rounds: []nextDecoderSchedule{schedule},
	})
}
