package main

import (
	"fmt"
	"math/big"
	"strconv"

	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
)

const aggregationErrorVersion = "zkfedlora/aggregation-error/v1"

type aggregationErrorClient struct {
	ID            uint64 `json:"client_id"`
	AdapterDigest string `json:"adapter_digest"`
	Weight        uint64 `json:"weight"`
}

type aggregationErrorPlan struct {
	Version            string                   `json:"version"`
	RoundState         string                   `json:"round_state"`
	Clients            []aggregationErrorClient `json:"clients"`
	CandidateDigest    string                   `json:"candidate_digest"`
	MaxSquaredResidual string                   `json:"max_squared_residual"`
}

type aggregationErrorWitness struct {
	Clients   []roundAdapter `json:"clients"`
	Candidate roundAdapter   `json:"candidate"`
}

func (p aggregationErrorPlan) assignment() (aggregationErrorCircuit, error) {
	var c aggregationErrorCircuit
	if !packedStatementTensors {
		return c, fmt.Errorf("aggregation errors require packed statements")
	}
	if p.Version != aggregationErrorVersion || len(p.Clients) != aggregationClientCount {
		return c, fmt.Errorf("expected a two-client aggregation error plan")
	}
	threshold, ok := new(big.Int).SetString(p.MaxSquaredResidual, 10)
	if !ok || threshold.Sign() < 0 || threshold.BitLen() > aggregationNormBits || threshold.String() != p.MaxSquaredResidual {
		return c, fmt.Errorf("invalid integer aggregation threshold")
	}
	state, err := canonicalDigest(p.RoundState)
	if err != nil {
		return c, err
	}
	limbs := nativeStatementLimbs(state[:])
	c.RoundState[0], c.RoundState[1] = limbs[0], limbs[1]
	c.Threshold = threshold
	fields := []fr.Element{fr.NewElement(aggregationErrorDomain), limbs[0], limbs[1]}
	var last uint64
	for i, client := range p.Clients {
		if client.ID <= last || client.Weight == 0 || client.Weight >= 1<<aggregationWeightBits {
			return c, fmt.Errorf("invalid client order, ID or weight")
		}
		adapter, err := decodeField(client.AdapterDigest)
		if err != nil || fieldHex(adapter) != client.AdapterDigest {
			return c, fmt.Errorf("invalid client adapter digest")
		}
		last = client.ID
		c.ClientIDs[i], c.Weights[i] = client.ID, client.Weight
		fields = append(fields, fr.NewElement(client.ID), fr.NewElement(client.Weight), adapter)
	}
	candidate, err := decodeField(p.CandidateDigest)
	if err != nil || fieldHex(candidate) != p.CandidateDigest {
		return c, fmt.Errorf("invalid candidate adapter digest")
	}
	var bound fr.Element
	bound.SetBigInt(threshold)
	c.Authorization = decoderHash(append(fields, candidate, bound)...)
	return c, nil
}

func loadAggregationErrorPlan(path string) (aggregationErrorPlan, aggregationErrorCircuit, error) {
	var p aggregationErrorPlan
	if err := readRoundJSON(path, maxRoundJSON, &p); err != nil {
		return p, aggregationErrorCircuit{}, err
	}
	c, err := p.assignment()
	return p, c, err
}

func fillAggregationFactors(target *aggregationFactors, source roundAdapter) error {
	if !source.valid() {
		return fmt.Errorf("invalid aggregation adapter shape or signed range")
	}
	for i, value := range source.A {
		target.A[i] = value
	}
	for i, value := range source.B {
		target.B[i] = value
	}
	return nil
}

func planAggregationError(receiptPath, candidatePath, firstWeight, secondWeight, threshold, output string) error {
	var receipt roundResult
	if err := readRoundJSON(receiptPath, maxRoundJSON, &receipt); err != nil {
		return err
	}
	var weights [aggregationClientCount]uint64
	for i, raw := range []string{firstWeight, secondWeight} {
		var err error
		weights[i], err = strconv.ParseUint(raw, 10, aggregationWeightBits)
		if err != nil || weights[i] == 0 {
			return fmt.Errorf("expected a positive %d-bit client weight", aggregationWeightBits)
		}
	}
	var candidate roundAdapter
	if err := readRoundJSON(candidatePath, maxRoundAdapterJSON, &candidate); err != nil {
		return err
	}
	if !candidate.valid() || len(receipt.Accepted) != aggregationClientCount {
		return fmt.Errorf("expected two accepted clients and a signed fixed-shape candidate")
	}
	p := aggregationErrorPlan{Version: aggregationErrorVersion, RoundState: receipt.StateDigest,
		CandidateDigest: hexDigest(candidate.digest()), MaxSquaredResidual: threshold}
	for i, client := range receipt.Accepted {
		p.Clients = append(p.Clients, aggregationErrorClient{client.ID, client.AdapterDigest, weights[i]})
	}
	if _, err := p.assignment(); err != nil {
		return err
	}
	return saveFixtureJSON(output, p)
}

func setupAggregationError(directory, mode string) error {
	if mode != "dense" && mode != "low-rank" {
		return fmt.Errorf("unknown aggregation error circuit %q", mode)
	}
	return setup(directory, &aggregationErrorCircuit{LowRank: mode == "low-rank"})
}

func proveAggregationError(keys, plan, witness, output string) error {
	_, c, err := loadAggregationErrorPlan(plan)
	if err != nil {
		return err
	}
	var input aggregationErrorWitness
	if err := readRoundJSON(witness, (aggregationClientCount+1)*maxRoundAdapterJSON, &input); err != nil {
		return err
	}
	if len(input.Clients) != aggregationClientCount {
		return fmt.Errorf("incorrect aggregation witness client count")
	}
	for i, client := range input.Clients {
		if err := fillAggregationFactors(&c.Clients[i], client); err != nil {
			return err
		}
	}
	if err := fillAggregationFactors(&c.Candidate, input.Candidate); err != nil {
		return err
	}
	proof, err := proveGroth16(keys, &c)
	if err != nil {
		return err
	}
	return save(output, proof)
}

func verifyAggregationError(key, receiptPath, planPath, candidatePath, proofPath string) error {
	p, c, err := loadAggregationErrorPlan(planPath)
	if err != nil {
		return err
	}
	var receipt roundResult
	if err := readRoundJSON(receiptPath, maxRoundJSON, &receipt); err != nil {
		return err
	}
	if p.RoundState != receipt.StateDigest || len(receipt.Accepted) != len(p.Clients) {
		return fmt.Errorf("plan differs from the audited round receipt")
	}
	for i, source := range receipt.Accepted {
		if source.ID != p.Clients[i].ID || source.AdapterDigest != p.Clients[i].AdapterDigest {
			return fmt.Errorf("plan differs from the audited round clients")
		}
	}
	var candidate roundAdapter
	if err := readRoundJSON(candidatePath, maxRoundAdapterJSON, &candidate); err != nil {
		return err
	}
	if !candidate.valid() || p.CandidateDigest != hexDigest(candidate.digest()) {
		return fmt.Errorf("published adapter differs from the authorized candidate")
	}
	proof, err := readLimited(proofPath, maxArithmeticProof)
	if err != nil {
		return err
	}
	if err := verifyGroth16(key, &c, proof); err != nil {
		return fmt.Errorf("invalid aggregation error proof: %w", err)
	}
	fmt.Printf("ACCEPT AGGREGATION ERROR %s threshold=%s\n", p.RoundState, p.MaxSquaredResidual)
	return nil
}
