package main

import (
	"zkfedlora/proof/internal/aggregation"

	"fmt"
	"math/big"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"

	"zkfedlora/proof/internal/processmetrics"
)

const (
	aggregationErrorVersion     = "zkfedlora/aggregation-error/v1"
	aggregationMixedRankVersion = "zkfedlora/aggregation-error/v2"
)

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
	OutputRank         int                      `json:"output_rank,omitempty"`
}

type aggregationErrorWitness struct {
	Clients   []roundAdapter `json:"clients"`
	Candidate roundAdapter   `json:"candidate"`
}

func (p aggregationErrorPlan) assignment() (aggregationErrorCircuit, error) {
	outputRank := rank
	if p.Version == aggregationMixedRankVersion && p.OutputRank != rank && validOutputRank(p.OutputRank) {
		outputRank = p.OutputRank
	} else if p.Version != aggregationErrorVersion || p.OutputRank != 0 {
		return aggregationErrorCircuit{}, fmt.Errorf("unsupported aggregation error plan version or output rank")
	}
	c, err := newAggregationErrorCircuit(len(p.Clients), outputRank)
	if err != nil {
		return c, err
	}
	if !packedStatementTensors {
		return c, fmt.Errorf("aggregation errors require packed statements")
	}
	threshold, ok := new(big.Int).SetString(p.MaxSquaredResidual, 10)
	if !ok || threshold.Sign() < 0 || threshold.BitLen() > aggregationErrorNormBits(len(p.Clients), outputRank) || threshold.String() != p.MaxSquaredResidual {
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
	for _, field := range aggregationErrorHashShape(len(p.Clients), outputRank) {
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

func fillAggregationFactors(a, b []frontend.Variable, source roundAdapter, factorRank int) error {
	if !source.validAtRank(factorRank) {
		return fmt.Errorf("invalid aggregation adapter shape or signed range")
	}
	for i, value := range source.A {
		a[i] = value
	}
	for i, value := range source.B {
		b[i] = value
	}
	return nil
}

func aggregationCandidateJSONLimit(outputRank int) int64 {
	return int64(max(2048, 64+20*outputRank*(inputWidth+outputWidth)))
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
	if err := readRoundJSON(candidatePath, aggregationCandidateJSONLimit(max(rank+1, minimumOutputRank)), &candidate); err != nil {
		return err
	}
	outputRank := len(candidate.A) / outputWidth
	if !validOutputRank(outputRank) || !candidate.validAtRank(outputRank) {
		return fmt.Errorf("invalid or unsupported signed candidate rank %d", outputRank)
	}
	p := aggregationErrorPlan{Version: aggregationErrorVersion, RoundState: receipt.StateDigest,
		CandidateDigest: hexDigest(candidate.digestAtRank(outputRank)), MaxSquaredResidual: threshold}
	if outputRank != rank {
		p.Version, p.OutputRank = aggregationMixedRankVersion, outputRank
	}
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

func aggregationErrorForMode(mode string, clientCount, outputRank int) (aggregationErrorCircuit, error) {
	c, err := newAggregationErrorCircuit(clientCount, outputRank)
	if err != nil {
		return c, err
	}
	if mode == "adaptive" {
		choice, err := aggregation.Select(inputWidth, outputWidth, clientCount, rank, outputRank)
		if err != nil {
			return c, err
		}
		mode = choice.Mode
	}
	if mode == "block-gram" {
		mode = "block-gram:" + strconv.Itoa(2*rank)
	}
	if raw, ok := strings.CutPrefix(mode, "block-gram:"); ok {
		size, err := strconv.Atoi(raw)
		if err != nil || size < 1 || size > clientCount*rank+outputRank || strconv.Itoa(size) != raw {
			return c, fmt.Errorf("invalid Gram block size %q", raw)
		}
		c.LowRank, c.BlockSize = true, size
		return c, nil
	}
	if mode != "dense" && mode != "low-rank" {
		return c, fmt.Errorf("unknown aggregation error circuit %q", mode)
	}
	c.LowRank = mode == "low-rank"
	return c, nil
}

func setupAggregationError(directory, mode string, clientCount, outputRank int) error {
	if mode == "backend" || mode == "adaptive" {
		root, c, err := registeredCircuit(mode+":"+directory, clientCount, outputRank)
		if err != nil {
			return err
		}
		return registerAggregation(root, &c)
	}
	c, err := aggregationErrorForMode(mode, clientCount, outputRank)
	if err != nil {
		return err
	}
	return setup(directory, &c)
}

func profileAggregationErrorConstraints(mode string, clientCount, outputRank int) error {
	c, err := aggregationErrorForMode(mode, clientCount, outputRank)
	if err != nil {
		return err
	}
	cs, err := frontend.Compile(curve.ScalarField(), r1cs.NewBuilder, &c)
	if err != nil {
		return err
	}
	fmt.Printf("AGGREGATION CONSTRAINTS width=%dx%d rank=%d clients=%d mode=%s count=%d",
		inputWidth, outputWidth, rank, clientCount, mode, cs.GetNbConstraints())
	if mode == "adaptive" {
		fmt.Printf(" selected=%s", aggregationID(&c))
	}
	if outputRank != rank {
		fmt.Printf(" output_rank=%d", outputRank)
	}
	fmt.Println()
	return nil
}

func proveAggregationErrorWith(plan, witness, output string, prove proveDecoderArithmetic) error {
	_, c, err := loadAggregationErrorPlan(plan)
	if err != nil {
		return err
	}
	outputRank := len(c.Candidate.A) / outputWidth
	var input aggregationErrorWitness
	if err := readRoundJSON(witness, int64(len(c.Clients)*maxRoundAdapterJSON+128)+aggregationCandidateJSONLimit(outputRank), &input); err != nil {
		return err
	}
	if len(input.Clients) != len(c.Clients) {
		return fmt.Errorf("incorrect aggregation witness client count")
	}
	for i, client := range input.Clients {
		if err := fillAggregationFactors(c.Clients[i].A[:], c.Clients[i].B[:], client, rank); err != nil {
			return err
		}
	}
	if err := fillAggregationFactors(c.Candidate.A, c.Candidate.B, input.Candidate, outputRank); err != nil {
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
		if registrySpec(keys) {
			dir, _, err := adaptiveKeys(keys, c.(*aggregationErrorCircuit))
			if err != nil {
				return nil, err
			}
			return proveGroth16Profiled(dir, c, profile)
		}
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
	var pinned string
	var pinnedLowRank bool
	if registrySpec(keys) {
		_, c, err := loadAggregationErrorPlan(plan)
		if err != nil {
			return err
		}
		keys, _, err = adaptiveKeys(keys, &c)
		if err != nil {
			return err
		}
		pinned = aggregationID(&c)
		pinnedLowRank = c.LowRank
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
		if err := proveAggregationErrorWith(plan, witness, path, func(a frontend.Circuit, p *decoderProfile) (groth16.Proof, error) {
			if pinned != "" {
				c := a.(*aggregationErrorCircuit)
				c.LowRank = pinnedLowRank
				if aggregationID(c) != pinned {
					return nil, fmt.Errorf("resident aggregation shape changed")
				}
			}
			return prover.proveAssignment(a, p)
		}); err != nil {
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
	outputRank := len(c.Candidate.A) / outputWidth
	if err := readRoundJSON(candidatePath, aggregationCandidateJSONLimit(outputRank), &candidate); err != nil {
		return candidate, err
	}
	if !candidate.validAtRank(outputRank) || p.CandidateDigest != hexDigest(candidate.digestAtRank(outputRank)) {
		return candidate, fmt.Errorf("published adapter differs from the authorized candidate")
	}
	proof, err := readLimited(proofPath, maxArithmeticProof)
	if err != nil {
		return candidate, err
	}
	if err := verifyAggregationKey(key, c, proof); err != nil {
		return candidate, fmt.Errorf("invalid aggregation error proof: %w", err)
	}
	return candidate, nil
}
