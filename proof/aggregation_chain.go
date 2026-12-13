package main

import (
	"encoding/json"
	"fmt"
	"path/filepath"
)

type equalWeightAggregation struct {
	key       string
	threshold string
}

// finalize takes the receipt reconstructed by the local-update proof verifier.
// Its output is the state that authorizes the next round's initial adapter.
func (policy equalWeightAggregation) finalize(receipt roundResult, directory string) (roundResult, error) {
	return policy.finalizeAtRank(receipt, directory, rank)
}

func (policy equalWeightAggregation) finalizeAtRank(receipt roundResult, directory string, target int) (roundResult, error) {
	p, c, err := loadAggregationErrorPlan(filepath.Join(directory, "aggregation-plan.json"))
	if err != nil {
		return roundResult{}, err
	}
	if target == rank && p.OutputRank != 0 {
		return roundResult{}, fmt.Errorf("fixed-rank chain does not authorize a rank change")
	}
	if target < rank {
		if rank != 5 || minimumOutputRank != 4 || target != minimumOutputRank || p.OutputRank != target {
			return roundResult{}, fmt.Errorf("expected a 5-to-4 reduction certificate")
		}
	} else if target != rank && (target != rank+1 || p.OutputRank != target) {
		return roundResult{}, fmt.Errorf("rank transition requires a lifted projection certificate")
	}
	if p.MaxSquaredResidual != policy.threshold {
		return roundResult{}, fmt.Errorf("aggregation threshold differs from the authorized policy")
	}
	for _, client := range p.Clients {
		if client.Weight != 1 {
			return roundResult{}, fmt.Errorf("aggregation policy requires unit weights")
		}
	}
	candidate, err := checkAggregationError(policy.key, receipt, p, &c,
		filepath.Join(directory, "candidate.json"), filepath.Join(directory, "aggregation-proof.bin"))
	if err != nil {
		return roundResult{}, err
	}
	binding, err := json.Marshal(p)
	if err != nil {
		return roundResult{}, err
	}
	receipt.StateDigest = hexDigest(hashNative("decoder-bounded-aggregation-state", binding))
	receipt.Adapter = candidate
	receipt.AdapterDigest = p.CandidateDigest
	return receipt, nil
}

func planNextAggregationRound(key, aggregationKey, planPath, directory, schedulePath, threshold, output string, target int) error {
	previous, err := readRoundAuthorization(planPath)
	if err != nil {
		return err
	}
	if target != rank && previous.plan.ProofScope != "projection" {
		return fmt.Errorf("only projection rounds support a rank transition")
	}
	var schedule nextDecoderSchedule
	if err := readRoundJSON(schedulePath, maxRoundJSON, &schedule); err != nil {
		return err
	}
	vk, err := loadGroth16Key(key)
	if err != nil {
		return err
	}
	admitted, err := checkRoundResult(vk, previous, filepath.Join(directory, "submissions"), filepath.Join(directory, "result.json"))
	if err != nil {
		return err
	}
	final, err := (equalWeightAggregation{aggregationKey, threshold}).finalizeAtRank(admitted, directory, target)
	if err != nil {
		return err
	}
	next, err := deriveNextDecoderPlanAtRank(previous, final, schedule, target)
	if err != nil {
		return err
	}
	if err := saveFixtureJSON(output, next.plan); err != nil {
		return err
	}
	fmt.Printf("PLANNED AGGREGATION ROUND %d from state %s\n", next.plan.Round, final.StateDigest)
	return nil
}
