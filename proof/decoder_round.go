package main

import (
	"zkfedlora/proof/internal/aggregation"

	"bytes"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"sync"

	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	"github.com/consensys/gnark/backend/groth16"
)

const (
	decoderRoundVersion    = "zkfedlora/decoder-round/" + statementVersion
	maxRoundClients        = aggregation.MaxClients
	maxLocalSteps          = 8
	localStepContextOffset = 32 + 2*8
	maxRoundJSON           = 64 * 1024
	maxRoundAdapterJSON    = max(2048, 64+20*rank*(inputWidth+outputWidth))
	projectionProofScope   = "projection"
)

type roundPlan struct {
	Version        string        `json:"version"`
	RunID          string        `json:"run_id"`
	Round          uint64        `json:"round"`
	ParentState    string        `json:"parent_state"`
	FrozenBase     string        `json:"frozen_base"`
	InitialAdapter string        `json:"initial_adapter"`
	MinAccepted    int           `json:"min_accepted"`
	LocalSteps     int           `json:"local_steps,omitempty"`
	ProofScope     string        `json:"proof_scope,omitempty"`
	Clients        []roundClient `json:"clients"`
}

type roundClient struct {
	ID          uint64 `json:"client_id"`
	DatasetRoot string `json:"dataset_root"`
	Slot        int    `json:"slot"`
}

type roundAuthorization struct {
	plan        roundPlan
	digest      [32]byte
	clientPlans map[uint64][]byte
}

type roundAdapter struct {
	A []int64 `json:"a"`
	B []int64 `json:"b"`
}

type acceptedClient struct {
	ID               uint64 `json:"client_id"`
	StatementDigest  string `json:"statement_digest"`
	ProofDigest      string `json:"proof_digest"`
	AdapterDigest    string `json:"adapter_digest"`
	LocalChainDigest string `json:"local_chain_digest,omitempty"`
}

type rejectedClient struct {
	ID     uint64 `json:"client_id"`
	Reason string `json:"reason"`
}

type roundResult struct {
	Version       string           `json:"version"`
	PlanDigest    string           `json:"plan_digest"`
	RunID         string           `json:"run_id"`
	Round         uint64           `json:"round"`
	ParentState   string           `json:"parent_state"`
	Accepted      []acceptedClient `json:"accepted"`
	Rejected      []rejectedClient `json:"rejected"`
	Adapter       roundAdapter     `json:"adapter"`
	AdapterDigest string           `json:"adapter_digest"`
	StateDigest   string           `json:"state_digest"`
}

func readRoundJSON(path string, limit int64, destination any) error {
	raw, err := readLimited(path, limit)
	if err != nil {
		return err
	}
	return decodeRoundJSON(raw, destination)
}

func decodeRoundJSON(raw []byte, destination any) error {
	reader := json.NewDecoder(bytes.NewReader(raw))
	reader.DisallowUnknownFields()
	if err := reader.Decode(destination); err != nil {
		return err
	}
	if reader.Decode(new(json.RawMessage)) != io.EOF {
		return fmt.Errorf("unexpected data after JSON")
	}
	return nil
}

func hexDigest(value [32]byte) string {
	return hex.EncodeToString(value[:])
}

func canonicalDigest(text string) ([32]byte, error) {
	var digest [32]byte
	raw, err := hex.DecodeString(text)
	if err != nil || len(raw) != len(digest) || hex.EncodeToString(raw) != text {
		return digest, fmt.Errorf("expected a canonical lowercase hex digest")
	}
	copy(digest[:], raw)
	return digest, nil
}

func roundStepContext(run, parent [32]byte, round, client uint64) []byte {
	result := append([]byte(nil), run[:]...)
	for _, id := range []uint64{round, client, 0} {
		result = binary.LittleEndian.AppendUint64(result, id)
	}
	return append(result, parent[:]...)
}

func authorizeRound(plan roundPlan) (roundAuthorization, error) {
	var result roundAuthorization
	if plan.Version != decoderRoundVersion || plan.Round == 0 || len(plan.Clients) > maxRoundClients ||
		plan.MinAccepted < 1 || plan.MinAccepted > len(plan.Clients) ||
		plan.LocalSteps < 0 || plan.LocalSteps > maxLocalSteps ||
		(plan.ProofScope != "" && plan.ProofScope != projectionProofScope) {
		return result, fmt.Errorf("invalid round version, size, or acceptance threshold")
	}
	fields := []string{plan.RunID, plan.ParentState, plan.FrozenBase, plan.InitialAdapter}
	var parsed [4][32]byte
	for i, value := range fields {
		digest, err := canonicalDigest(value)
		if err != nil {
			return result, fmt.Errorf("invalid round identifier or model digest: %w", err)
		}
		parsed[i] = digest
	}
	plan.Clients = slices.Clone(plan.Clients)
	sort.Slice(plan.Clients, func(i, j int) bool { return plan.Clients[i].ID < plan.Clients[j].ID })
	config := hashNative("unit-scale-centered-sgd", configEncoding())
	clientPlans := make(map[uint64][]byte, len(plan.Clients))
	for _, client := range plan.Clients {
		if client.ID == 0 || client.Slot < 0 || client.Slot >= decoderSlots {
			return result, fmt.Errorf("invalid round client identifier or dataset slot")
		}
		if _, ok := clientPlans[client.ID]; ok {
			return result, fmt.Errorf("duplicate round client %d", client.ID)
		}
		step := append([]byte(statementPrefix), roundStepContext(parsed[0], parsed[1], plan.Round, client.ID)...)
		for _, value := range [3][32]byte{config, parsed[2], parsed[3]} {
			step = append(step, value[:]...)
		}
		if plan.ProofScope == projectionProofScope {
			if client.DatasetRoot != "" || client.Slot != 0 {
				return result, fmt.Errorf("projection rounds do not authorize dataset membership")
			}
			clientPlans[client.ID] = projectionStepPlan(step)
		} else {
			root, err := decodeField(client.DatasetRoot)
			if err != nil || fieldHex(root) != client.DatasetRoot {
				return result, fmt.Errorf("invalid dataset root for client %d", client.ID)
			}
			clientPlans[client.ID] = (decoderStatement{Step: step, Root: root, Slot: uint8(client.Slot)}).plan()
		}
	}
	encoded, err := json.Marshal(plan)
	if err != nil {
		return result, err
	}
	return roundAuthorization{plan: plan, digest: hashNative("decoder-round-plan", encoded), clientPlans: clientPlans}, nil
}

func (a roundAdapter) valid() bool {
	return a.validAtRank(rank)
}

func (a roundAdapter) validAtRank(adapterRank int) bool {
	if len(a.A) != adapterRank*outputWidth || len(a.B) != inputWidth*adapterRank {
		return false
	}
	for _, tensor := range [][]int64{a.A, a.B} {
		for _, value := range tensor {
			if value < -(1<<(valueBits-1)) || value >= 1<<(valueBits-1) {
				return false
			}
		}
	}
	return true
}

func (a roundAdapter) digest() [32]byte {
	return a.digestAtRank(rank)
}

func (a roundAdapter) digestAtRank(adapterRank int) [32]byte {
	if poseidonStatements {
		fields := append([]fr.Element{fr.NewElement(statementAdapterDomain)}, nativeStatementTensor(a.A, adapterRank, outputWidth)...)
		fields = append(fields, nativeStatementTensor(a.B, inputWidth, adapterRank)...)
		hash := decoderHash(fields...)
		return hash.Bytes()
	}
	return hashNative("adapter", encodeSignedTensor(a.A, adapterRank, outputWidth), encodeSignedTensor(a.B, inputWidth, adapterRank))
}

func clientDir(root string, id uint64) string {
	return filepath.Join(root, fmt.Sprintf("client-%d", id))
}

func localStepDir(directory string, step, steps int) string {
	if steps <= 1 {
		return directory
	}
	return filepath.Join(directory, fmt.Sprintf("step-%d", step))
}

func projectionStepPlan(step []byte) []byte {
	return step[len(statementPrefix) : len(statementPrefix)+contextSize+3*32]
}

func admitRoundClient(vk groth16.VerifyingKey, directory string, id uint64, expected []byte, scope string,
	loadParameters func() (linkedVerificationParameters, error),
) (acceptedClient, roundAdapter, string) {
	receipt := acceptedClient{ID: id}
	var adapter roundAdapter
	path := filepath.Join(directory, "statement.bin")
	var statement decoderStatement
	var actualPlan, statementBytes []byte
	var err error
	if scope == projectionProofScope {
		statement.Step, err = readStatement(path)
		if err == nil {
			actualPlan, statementBytes = projectionStepPlan(statement.Step), statement.Step
		}
	} else {
		statement, err = readDecoderStatement(path)
		if err == nil {
			actualPlan, statementBytes = statement.plan(), statement.bytes()
		}
	}
	if err != nil {
		return receipt, adapter, "invalid_statement"
	}
	if !bytes.Equal(expected, actualPlan) {
		return receipt, adapter, "unauthorized_statement"
	}
	if err := readRoundJSON(filepath.Join(directory, "adapter.json"), maxRoundAdapterJSON, &adapter); err != nil || !adapter.valid() {
		return receipt, adapter, "invalid_adapter"
	}
	adapterDigest := adapter.digest()
	if !bytes.Equal(statement.Step[len(statement.Step)-32:], adapterDigest[:]) {
		return receipt, adapter, "adapter_mismatch"
	}
	bundle, err := readLimited(filepath.Join(directory, "decoder.bin"), int64(maxLinkedBytes))
	if err != nil {
		return receipt, adapter, "invalid_proof"
	}
	if scope == projectionProofScope {
		err = checkProjectionBundle(vk, statement.Step, bundle, loadParameters)
	} else {
		_, err = checkDecoderBundle(vk, statement, bundle, loadParameters)
	}
	if err != nil {
		return receipt, adapter, "invalid_proof"
	}
	receipt.StatementDigest = hexDigest(hashNative("decoder-statement", statementBytes))
	receipt.ProofDigest = hexDigest(hashNative("decoder-round-client-proof", bundle))
	receipt.AdapterDigest = hexDigest(adapterDigest)
	return receipt, adapter, ""
}

func admitClientLocalSteps(vk groth16.VerifyingKey, directory string, id uint64, expected []byte, steps int, scope string,
	loadParameters func() (linkedVerificationParameters, error),
) (acceptedClient, roundAdapter, string) {
	if steps <= 1 {
		return admitRoundClient(vk, directory, id, expected, scope, loadParameters)
	}
	expected = slices.Clone(expected)
	var terminal acceptedClient
	var adapter roundAdapter
	chain := make([]byte, 0, steps*3*64)
	for step := range steps {
		indexOffset := len(expected) - (contextSize + 3*32) + localStepContextOffset
		binary.LittleEndian.PutUint64(expected[indexOffset:], uint64(step))
		var rejection string
		terminal, adapter, rejection = admitRoundClient(vk, localStepDir(directory, step, steps), id, expected, scope, loadParameters)
		if rejection != "" {
			return acceptedClient{ID: id}, roundAdapter{}, fmt.Sprintf("local_step_%d_%s", step, rejection)
		}
		// Each receipt contains fixed-length canonical hexadecimal digests.
		chain = append(chain, terminal.StatementDigest...)
		chain = append(chain, terminal.ProofDigest...)
		chain = append(chain, terminal.AdapterDigest...)
		digest := adapter.digest()
		copy(expected[len(expected)-len(digest):], digest[:])
	}
	terminal.LocalChainDigest = hexDigest(hashNative("decoder-local-step-chain", chain))
	return terminal, adapter, ""
}

// floor(sum/count + 1/2), including signed ties.
func roundAverage(sum, count int64) int64 {
	numerator, denominator := 2*sum+count, 2*count
	quotient := numerator / denominator
	if numerator%denominator < 0 {
		quotient--
	}
	return quotient
}

func averageAdapters(adapters []roundAdapter) roundAdapter {
	output := roundAdapter{A: make([]int64, rank*outputWidth), B: make([]int64, inputWidth*rank)}
	for _, input := range adapters {
		for i, value := range input.A {
			output.A[i] += value
		}
		for i, value := range input.B {
			output.B[i] += value
		}
	}
	for _, tensor := range [][]int64{output.A, output.B} {
		for i, value := range tensor {
			tensor[i] = roundAverage(value, int64(len(adapters)))
		}
	}
	return output
}

func readRoundAuthorization(planPath string) (roundAuthorization, error) {
	var plan roundPlan
	if err := readRoundJSON(planPath, maxRoundJSON, &plan); err != nil {
		return roundAuthorization{}, err
	}
	return authorizeRound(plan)
}

func collectRound(keyPath, planPath, submissions string) (roundResult, error) {
	authorized, err := readRoundAuthorization(planPath)
	if err != nil {
		return roundResult{}, err
	}
	vk, err := loadGroth16Key(keyPath)
	if err != nil {
		return roundResult{}, err
	}
	return collectAuthorizedRound(vk, authorized, submissions)
}

func roundVerifyWorkers(clients int) (int, error) {
	raw := os.Getenv("ZKFED_ROUND_VERIFY_WORKERS")
	if raw == "" {
		return 1, nil
	}
	workers, err := strconv.Atoi(raw)
	if err != nil || workers < 1 || workers > maxRoundClients {
		return 0, fmt.Errorf("ZKFED_ROUND_VERIFY_WORKERS must be an integer in [1,%d]", maxRoundClients)
	}
	return min(workers, clients), nil
}

func collectAuthorizedRound(vk groth16.VerifyingKey, authorized roundAuthorization, submissions string) (roundResult, error) {
	plan := authorized.plan
	workers, err := roundVerifyWorkers(len(plan.Clients))
	if err != nil {
		return roundResult{}, err
	}
	loadParameters := decoderVerificationParameters
	if plan.ProofScope == projectionProofScope {
		loadParameters = projectionVerificationParameters
	}
	switch os.Getenv("ZKFED_ROUND_REUSE_PARAMETERS") {
	case "", "1":
		// Initialize lazily for the first decodable proof and discard at the
		// end of the round. OnceValues also shares errors with concurrent workers.
		loadParameters = sync.OnceValues(loadParameters)
	case "0":
		// Baseline for measurements that reconstruct parameters per proof.
	default:
		return roundResult{}, fmt.Errorf("ZKFED_ROUND_REUSE_PARAMETERS must be 0 or 1")
	}
	type admission struct {
		receipt   acceptedClient
		adapter   roundAdapter
		rejection string
	}
	admissions := make([]admission, len(plan.Clients))
	verify := func(index int) {
		client := plan.Clients[index]
		receipt, adapter, rejection := admitClientLocalSteps(vk, clientDir(submissions, client.ID), client.ID,
			authorized.clientPlans[client.ID], plan.LocalSteps, plan.ProofScope, loadParameters)
		admissions[index] = admission{receipt, adapter, rejection}
	}
	if workers == 1 {
		for index := range admissions {
			verify(index)
		}
	} else {
		// The key and authorization are read-only. Each worker writes its
		// own result slots. Receipt construction below uses canonical order.
		var group sync.WaitGroup
		for first := range workers {
			group.Go(func() {
				for index := first; index < len(admissions); index += workers {
					verify(index)
				}
			})
		}
		group.Wait()
	}
	result := roundResult{
		Version: decoderRoundVersion, PlanDigest: hexDigest(authorized.digest), RunID: plan.RunID,
		Round: plan.Round, ParentState: plan.ParentState,
		Accepted: make([]acceptedClient, 0, len(plan.Clients)), Rejected: make([]rejectedClient, 0, len(plan.Clients)),
	}
	adapters := make([]roundAdapter, 0, len(plan.Clients))
	for _, one := range admissions {
		if one.rejection != "" {
			result.Rejected = append(result.Rejected, rejectedClient{one.receipt.ID, one.rejection})
			continue
		}
		result.Accepted = append(result.Accepted, one.receipt)
		adapters = append(adapters, one.adapter)
	}
	if len(adapters) < plan.MinAccepted {
		return roundResult{}, fmt.Errorf("round needs %d valid clients, accepted %d; rejected %v",
			plan.MinAccepted, len(adapters), result.Rejected)
	}
	result.Adapter = averageAdapters(adapters)
	aggregateDigest := result.Adapter.digest()
	result.AdapterDigest = hexDigest(aggregateDigest)
	accepted, err := json.Marshal(result.Accepted)
	if err != nil {
		return roundResult{}, err
	}
	result.StateDigest = hexDigest(hashNative("decoder-round-state", authorized.digest[:], accepted, aggregateDigest[:]))
	return result, nil
}

func aggregateDecoderRound(keyPath, planPath, submissions, output string) error {
	result, err := collectRound(keyPath, planPath, submissions)
	if err != nil {
		return err
	}
	raw, err := json.MarshalIndent(result, "", "  ")
	if err != nil {
		return err
	}
	if err := save(output, bytes.NewReader(append(raw, '\n'))); err != nil {
		return err
	}
	fmt.Printf("FINALIZED ROUND %d %s (%d accepted, %d rejected)\n",
		result.Round, result.StateDigest, len(result.Accepted), len(result.Rejected))
	return nil
}

func verifyDecoderRound(keyPath, planPath, submissions, output string) error {
	authorized, err := readRoundAuthorization(planPath)
	if err != nil {
		return err
	}
	vk, err := loadGroth16Key(keyPath)
	if err != nil {
		return err
	}
	expected, err := checkRoundResult(vk, authorized, submissions, output)
	if err != nil {
		return err
	}
	fmt.Printf("ACCEPT ROUND %d %s\n", expected.Round, expected.StateDigest)
	return nil
}

func checkRoundResult(vk groth16.VerifyingKey, authorized roundAuthorization, submissions, output string) (roundResult, error) {
	var claimed roundResult
	if err := readRoundJSON(output, maxRoundJSON, &claimed); err != nil {
		return roundResult{}, err
	}
	return verifyRoundReceipt(vk, authorized, submissions, claimed)
}

func verifyRoundReceipt(vk groth16.VerifyingKey, authorized roundAuthorization, submissions string, claimed roundResult) (roundResult, error) {
	expected, err := collectAuthorizedRound(vk, authorized, submissions)
	if err != nil {
		return roundResult{}, err
	}
	actualBytes, err := json.Marshal(claimed)
	if err != nil {
		return roundResult{}, err
	}
	expectedBytes, err := json.Marshal(expected)
	if err != nil {
		return roundResult{}, err
	}
	if !bytes.Equal(actualBytes, expectedBytes) {
		return roundResult{}, fmt.Errorf("round result differs from verified submissions")
	}
	return expected, nil
}
