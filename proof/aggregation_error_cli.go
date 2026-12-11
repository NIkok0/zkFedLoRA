package main

import (
	"fmt"
	"math/big"
	"os"
	"path/filepath"
	"strconv"
	"time"

	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"

	"zkfedlora/proof/internal/processmetrics"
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
	c, err := newAggregationErrorCircuit(len(p.Clients))
	if err != nil {
		return c, err
	}
	if !packedStatementTensors {
		return c, fmt.Errorf("aggregation errors require packed statements")
	}
	if p.Version != aggregationErrorVersion {
		return c, fmt.Errorf("unsupported aggregation error plan version")
	}
	threshold, ok := new(big.Int).SetString(p.MaxSquaredResidual, 10)
	if !ok || threshold.Sign() < 0 || threshold.BitLen() > aggregationErrorNormBits(len(p.Clients)) || threshold.String() != p.MaxSquaredResidual {
		return c, fmt.Errorf("invalid integer aggregation threshold")
	}
	state, err := canonicalDigest(p.RoundState)
	if err != nil {
		return c, err
	}
	limbs := nativeStatementLimbs(state[:])
	c.RoundState[0], c.RoundState[1] = limbs[0], limbs[1]
	c.Threshold = threshold
	fields := make([]fr.Element, 0, 6+3*len(p.Clients))
	for _, field := range aggregationErrorHashShape(len(p.Clients)) {
		fields = append(fields, fr.NewElement(field))
	}
	fields = append(fields, limbs[0], limbs[1])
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

func planAggregationError(receiptPath, candidatePath string, rawWeights []string, threshold, output string) error {
	var receipt roundResult
	if err := readRoundJSON(receiptPath, maxRoundJSON, &receipt); err != nil {
		return err
	}
	if len(receipt.Accepted) != len(rawWeights) {
		return fmt.Errorf("expected one weight per accepted client")
	}
	var candidate roundAdapter
	if err := readRoundJSON(candidatePath, maxRoundAdapterJSON, &candidate); err != nil {
		return err
	}
	if !candidate.valid() {
		return fmt.Errorf("expected a signed fixed-shape candidate")
	}
	p := aggregationErrorPlan{Version: aggregationErrorVersion, RoundState: receipt.StateDigest,
		CandidateDigest: hexDigest(candidate.digest()), MaxSquaredResidual: threshold}
	for i, client := range receipt.Accepted {
		weight, err := strconv.ParseUint(rawWeights[i], 10, aggregationWeightBits)
		if err != nil || weight == 0 {
			return fmt.Errorf("expected a positive %d-bit client weight", aggregationWeightBits)
		}
		p.Clients = append(p.Clients, aggregationErrorClient{client.ID, client.AdapterDigest, weight})
	}
	if _, err := p.assignment(); err != nil {
		return err
	}
	return saveFixtureJSON(output, p)
}

func aggregationErrorForMode(mode string, clientCount int) (aggregationErrorCircuit, error) {
	c, err := newAggregationErrorCircuit(clientCount)
	if err != nil {
		return c, err
	}
	if mode != "dense" && mode != "low-rank" {
		return c, fmt.Errorf("unknown aggregation error circuit %q", mode)
	}
	c.LowRank = mode == "low-rank"
	return c, nil
}

func setupAggregationError(directory, mode string, clientCount int) error {
	c, err := aggregationErrorForMode(mode, clientCount)
	if err != nil {
		return err
	}
	return setup(directory, &c)
}

func profileAggregationErrorConstraints(mode string, clientCount int) error {
	c, err := aggregationErrorForMode(mode, clientCount)
	if err != nil {
		return err
	}
	cs, err := frontend.Compile(curve.ScalarField(), r1cs.NewBuilder, &c)
	if err != nil {
		return err
	}
	fmt.Printf("AGGREGATION CONSTRAINTS width=%dx%d rank=%d clients=%d mode=%s count=%d\n",
		inputWidth, outputWidth, rank, clientCount, mode, cs.GetNbConstraints())
	return nil
}

func proveAggregationErrorWith(plan, witness, output string, prove proveDecoderArithmetic) error {
	_, c, err := loadAggregationErrorPlan(plan)
	if err != nil {
		return err
	}
	var input aggregationErrorWitness
	if err := readRoundJSON(witness, int64((len(c.Clients)+1)*maxRoundAdapterJSON+128), &input); err != nil {
		return err
	}
	if len(input.Clients) != len(c.Clients) {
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
	proof, err := prove(&c, nil)
	if err != nil {
		return err
	}
	return save(output, proof)
}

func proveAggregationError(keys, plan, witness, output string) error {
	return proveAggregationErrorWith(plan, witness, output, func(c frontend.Circuit, profile *decoderProfile) (groth16.Proof, error) {
		return proveGroth16Profiled(keys, c, profile)
	})
}

func benchmarkResidentAggregationError(keys, plan, witness, output string, repeats int) error {
	if repeats < 1 || repeats > 20 {
		return fmt.Errorf("expected 1–20 resident samples")
	}
	if err := os.Mkdir(output, 0700); err != nil {
		return err
	}
	start := time.Now()
	prover, err := loadGroth16Prover(keys, nil)
	if err != nil {
		return err
	}
	fmt.Printf("AGGREGATION RESIDENT STARTUP ms=%.6f\n", float64(time.Since(start))/float64(time.Millisecond))
	for trial := 0; trial <= repeats; trial++ {
		path := filepath.Join(output, fmt.Sprintf("proof-%d.bin", trial))
		start := time.Now()
		if err := proveAggregationErrorWith(plan, witness, path, prover.proveAssignment); err != nil {
			return err
		}
		elapsed := float64(time.Since(start)) / float64(time.Millisecond)
		rss, err := processmetrics.PeakRSSKiB()
		if err != nil {
			return err
		}
		fmt.Printf("AGGREGATION RESIDENT trial=%d ms=%.6f peak_kib=%d\n", trial, elapsed, rss)
	}
	return nil
}

func verifyAggregationError(key, receiptPath, planPath, candidatePath, proofPath string) error {
	var receipt roundResult
	if err := readRoundJSON(receiptPath, maxRoundJSON, &receipt); err != nil {
		return err
	}
	p, c, err := loadAggregationErrorPlan(planPath)
	if err != nil {
		return err
	}
	if _, err := checkAggregationError(key, receipt, p, &c, candidatePath, proofPath); err != nil {
		return err
	}
	fmt.Printf("ACCEPT AGGREGATION ERROR %s threshold=%s\n", p.RoundState, p.MaxSquaredResidual)
	return nil
}

func checkAggregationError(key string, receipt roundResult, p aggregationErrorPlan, c *aggregationErrorCircuit,
	candidatePath, proofPath string,
) (roundAdapter, error) {
	var candidate roundAdapter
	if p.RoundState != receipt.StateDigest || len(receipt.Accepted) != len(p.Clients) {
		return candidate, fmt.Errorf("plan differs from the audited round receipt")
	}
	for i, source := range receipt.Accepted {
		if source.ID != p.Clients[i].ID || source.AdapterDigest != p.Clients[i].AdapterDigest {
			return candidate, fmt.Errorf("plan differs from the audited round clients")
		}
	}
	if err := readRoundJSON(candidatePath, maxRoundAdapterJSON, &candidate); err != nil {
		return candidate, err
	}
	if !candidate.valid() || p.CandidateDigest != hexDigest(candidate.digest()) {
		return candidate, fmt.Errorf("published adapter differs from the authorized candidate")
	}
	proof, err := readLimited(proofPath, maxArithmeticProof)
	if err != nil {
		return candidate, err
	}
	if err := verifyGroth16(key, c, proof); err != nil {
		return candidate, fmt.Errorf("invalid aggregation error proof: %w", err)
	}
	return candidate, nil
}
