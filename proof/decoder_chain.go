package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"path/filepath"
)

const (
	nextDecoderRoundVersion = "zkfedlora/decoder-schedule/" + statementVersion
	decoderChainVersion     = "zkfedlora/decoder-chain/" + statementVersion
	maxDecoderSchedules     = 64
	maxDecoderChainJSON     = 1 << 20
)

type nextDecoderSchedule struct {
	Version     string        `json:"version"`
	Round       uint64        `json:"round"`
	MinAccepted int           `json:"min_accepted"`
	LocalSteps  int           `json:"local_steps,omitempty"`
	Clients     []roundClient `json:"clients"`
}

type decoderChainSchedule struct {
	Version string                `json:"version"`
	Rounds  []nextDecoderSchedule `json:"rounds"`
}

func deriveNextDecoderPlan(previous roundAuthorization, result roundResult, schedule nextDecoderSchedule) (roundAuthorization, error) {
	return deriveNextDecoderPlanAtRank(previous, result, schedule, rank)
}

func deriveNextDecoderPlanAtRank(previous roundAuthorization, result roundResult, schedule nextDecoderSchedule, target int) (roundAuthorization, error) {
	if schedule.Version != nextDecoderRoundVersion || previous.plan.Round == math.MaxUint64 ||
		schedule.Round != previous.plan.Round+1 {
		return roundAuthorization{}, fmt.Errorf("schedule must authorize exactly the next round")
	}
	if result.Version != decoderRoundVersion || result.Round != previous.plan.Round ||
		result.PlanDigest != hexDigest(previous.digest) || result.RunID != previous.plan.RunID ||
		result.ParentState != previous.plan.ParentState || !result.Adapter.validAtRank(target) ||
		result.AdapterDigest != hexDigest(result.Adapter.digestAtRank(target)) {
		return roundAuthorization{}, fmt.Errorf("previous result does not match its authorized round or adapter")
	}
	if _, err := canonicalDigest(result.StateDigest); err != nil {
		return roundAuthorization{}, fmt.Errorf("invalid previous state digest: %w", err)
	}
	return authorizeRound(roundPlan{
		Version: decoderRoundVersion, RunID: previous.plan.RunID, Round: schedule.Round,
		ParentState: result.StateDigest, FrozenBase: previous.plan.FrozenBase, InitialAdapter: result.AdapterDigest,
		MinAccepted: schedule.MinAccepted, LocalSteps: schedule.LocalSteps, ProofScope: previous.plan.ProofScope, Clients: schedule.Clients,
	})
}

func planNextDecoderRound(keyPath, planPath, submissions, resultPath, schedulePath, output string) error {
	previous, err := readRoundAuthorization(planPath)
	if err != nil {
		return err
	}
	var schedule nextDecoderSchedule
	if err := readRoundJSON(schedulePath, maxRoundJSON, &schedule); err != nil {
		return err
	}
	vk, err := loadGroth16Key(keyPath)
	if err != nil {
		return err
	}
	result, err := checkRoundResult(vk, previous, submissions, resultPath)
	if err != nil {
		return fmt.Errorf("cannot advance previous round: %w", err)
	}
	var next roundAuthorization
	next, err = deriveNextDecoderPlan(previous, result, schedule)
	if err != nil {
		return err
	}
	raw, err := json.MarshalIndent(next.plan, "", "  ")
	if err != nil {
		return err
	}
	if err := save(output, bytes.NewReader(append(raw, '\n'))); err != nil {
		return err
	}
	fmt.Printf("PLANNED ROUND %d from state %s\n", next.plan.Round, result.StateDigest)
	return nil
}

func decoderRoundDir(root string, round uint64) string {
	return filepath.Join(root, fmt.Sprintf("round-%d", round))
}

func verifyDecoderChain(keyPath, genesisPath, schedulePath, root string) error {
	return verifyDecoderChainWith(keyPath, genesisPath, schedulePath, root, nil)
}

func verifyDecoderChainWith(keyPath, genesisPath, schedulePath, root string,
	finalize func(roundResult, string) (roundResult, error),
) error {
	expected, err := readRoundAuthorization(genesisPath)
	if err != nil {
		return err
	}
	var schedule decoderChainSchedule
	if err := readRoundJSON(schedulePath, maxDecoderChainJSON, &schedule); err != nil {
		return err
	}
	if schedule.Version != decoderChainVersion || len(schedule.Rounds) == 0 || len(schedule.Rounds) > maxDecoderSchedules {
		return fmt.Errorf("invalid decoder chain schedule")
	}
	vk, err := loadGroth16Key(keyPath)
	if err != nil {
		return err
	}
	for i := 0; i <= len(schedule.Rounds); i++ {
		round := expected.plan.Round
		directory := decoderRoundDir(root, round)
		observed, err := readRoundAuthorization(filepath.Join(directory, "plan.json"))
		if err != nil {
			return fmt.Errorf("round %d plan: %w", round, err)
		}
		if observed.digest != expected.digest {
			return fmt.Errorf("round %d plan does not match the authorized chain", round)
		}
		result, err := checkRoundResult(vk, expected, filepath.Join(directory, "submissions"), filepath.Join(directory, "result.json"))
		if err != nil {
			return fmt.Errorf("round %d: %w", round, err)
		}
		if finalize != nil {
			result, err = finalize(result, directory)
			if err != nil {
				return fmt.Errorf("round %d aggregation: %w", round, err)
			}
		}
		if i == len(schedule.Rounds) {
			fmt.Printf("ACCEPT CHAIN %d rounds, head round %d state %s\n", i+1, round, result.StateDigest)
			break
		}
		expected, err = deriveNextDecoderPlan(expected, result, schedule.Rounds[i])
		if err != nil {
			return fmt.Errorf("advance chain after round %d: %w", round, err)
		}
	}
	return nil
}
