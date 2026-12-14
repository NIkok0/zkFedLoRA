package main

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"

	"github.com/consensys/gnark-crypto/ecc"
	curveEncoding "github.com/consensys/gnark-crypto/ecc/bn254"
	"github.com/consensys/gnark/backend/groth16"
	bn254Groth16 "github.com/consensys/gnark/backend/groth16/bn254"
	"github.com/consensys/gnark/backend/witness"
	"github.com/consensys/gnark/constraint"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"

	"zkfedlora/proof/internal/processmetrics"
)

const curve = ecc.BN254

func save(path string, value io.WriterTo) error {
	file, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
	if err != nil {
		return err
	}
	_, writeErr := value.WriteTo(file)
	closeErr := file.Close()
	if writeErr != nil {
		return writeErr
	}
	return closeErr
}

func load(path string, value io.ReaderFrom) error {
	file, err := os.Open(path)
	if err != nil {
		return err
	}
	defer file.Close()
	_, err = value.ReadFrom(file)
	return err
}

func setup(directory string, circuit frontend.Circuit) error {
	if err := os.Mkdir(directory, 0700); err != nil {
		return err
	}
	cs, err := frontend.Compile(curve.ScalarField(), r1cs.NewBuilder, circuit)
	if err != nil {
		return err
	}
	pk, vk, err := groth16.Setup(cs)
	if err != nil {
		return err
	}
	artifacts := []struct {
		name  string
		value io.WriterTo
	}{{"circuit.bin", cs}, {"pk.bin", pk}, {"vk.bin", vk}}
	for _, artifact := range artifacts {
		if err := save(filepath.Join(directory, artifact.name), artifact.value); err != nil {
			return err
		}
	}
	fmt.Printf("Setup complete: %d constraints\n", cs.GetNbConstraints())
	return nil
}

func prove(directory, statementPath, witnessPath, proofPath string) error {
	statement, err := readStatement(statementPath)
	if err != nil {
		return err
	}
	assignment, err := privateAssignment(statement, witnessPath)
	if err != nil {
		return err
	}
	proof, err := proveGroth16(directory, &assignment)
	if err != nil {
		return err
	}
	return save(proofPath, proof)
}

func proveGroth16(directory string, assignment frontend.Circuit) (groth16.Proof, error) {
	return proveGroth16Profiled(directory, assignment, nil)
}

func proveGroth16Profiled(directory string, assignment frontend.Circuit, profile *decoderProfile) (groth16.Proof, error) {
	full, err := groth16Witness(assignment, profile)
	if err != nil {
		return nil, err
	}
	prover, err := loadGroth16Prover(directory, profile)
	if err != nil {
		return nil, err
	}
	return prover.prove(full, profile)
}

func groth16Witness(assignment frontend.Circuit, profile *decoderProfile) (witness.Witness, error) {
	full, err := frontend.NewWitness(assignment, curve.ScalarField())
	profile.lap("groth16_witness_ms")
	return full, err
}

type groth16Prover struct {
	cs constraint.ConstraintSystem
	pk groth16.ProvingKey
}

func loadGroth16Prover(directory string, profile *decoderProfile) (groth16Prover, error) {
	cs := groth16.NewCS(curve)
	if err := load(filepath.Join(directory, "circuit.bin"), cs); err != nil {
		return groth16Prover{}, fmt.Errorf("load constraint system: %w", err)
	}
	profile.lap("circuit_load_ms")
	pk := groth16.NewProvingKey(curve)
	if err := load(filepath.Join(directory, "pk.bin"), pk); err != nil {
		return groth16Prover{}, fmt.Errorf("load proving key: %w", err)
	}
	profile.lap("proving_key_load_ms")
	return groth16Prover{cs: cs, pk: pk}, nil
}

func (p groth16Prover) prove(full witness.Witness, profile *decoderProfile) (groth16.Proof, error) {
	proof, err := groth16.Prove(p.cs, p.pk, full)
	profile.lap("groth16_prove_ms")
	return proof, err
}

func (p groth16Prover) proveAssignment(assignment frontend.Circuit, profile *decoderProfile) (groth16.Proof, error) {
	full, err := groth16Witness(assignment, profile)
	if err != nil {
		return nil, err
	}
	return p.prove(full, profile)
}

func verify(keyPath, statementPath, proofPath string) error {
	statement, err := readStatement(statementPath)
	if err != nil {
		return err
	}
	assignment, err := publicAssignment(statement)
	if err != nil {
		return err
	}
	encoded, err := readLimited(proofPath, 4096)
	if err != nil {
		return err
	}
	if err := verifyGroth16(keyPath, &assignment, encoded); err != nil {
		return err
	}
	digest := hashNative("step-statement", statement)
	fmt.Printf("ACCEPT %x\n", digest)
	return nil
}

func verifyGroth16(keyPath string, assignment frontend.Circuit, encoded []byte) error {
	vk, err := loadGroth16Key(keyPath)
	if err != nil {
		return err
	}
	return verifyGroth16WithKey(vk, assignment, encoded)
}

func loadGroth16Key(keyPath string) (groth16.VerifyingKey, error) {
	vk := groth16.NewVerifyingKey(curve)
	if err := load(keyPath, vk); err != nil {
		return nil, err
	}
	return vk, nil
}

func verifyGroth16WithKey(vk groth16.VerifyingKey, assignment frontend.Circuit, encoded []byte) error {
	public, err := frontend.NewWitness(assignment, curve.ScalarField(), frontend.PublicOnly())
	if err != nil {
		return err
	}
	if !validProofFrame(encoded, len(vk.(*bn254Groth16.VerifyingKey).CommitmentKeys)) {
		return fmt.Errorf("invalid compressed proof frame")
	}
	proof := groth16.NewProof(curve)
	reader := bytes.NewReader(encoded)
	if _, err := proof.ReadFrom(reader); err != nil {
		return err
	}
	if reader.Len() != 0 {
		return fmt.Errorf("trailing proof bytes")
	}
	return groth16.Verify(proof, vk, public)
}

func validProofFrame(encoded []byte, commitments int) bool {
	const g1 = curveEncoding.SizeOfG1AffineCompressed
	const g2 = curveEncoding.SizeOfG2AffineCompressed
	const countOffset = 2*g1 + g2
	if len(encoded) != countOffset+4+g1*(commitments+1) {
		return false
	}
	if binary.BigEndian.Uint32(encoded[countOffset:countOffset+4]) != uint32(commitments) {
		return false
	}
	for _, offset := range []int{0, g1, g1 + g2} {
		if encoded[offset]>>6 == 0 {
			return false
		}
	}
	for offset := countOffset + 4; offset < len(encoded); offset += g1 {
		if encoded[offset]>>6 == 0 {
			return false
		}
	}
	return true
}

func run(args []string) error {
	if (len(args) == 1 || len(args) == 2) && args[0] == "profile-minimum-rank" ||
		(len(args) == 2 || len(args) == 3) && args[0] == "setup-minimum-rank" {
		clients := 4
		setupMode := args[0] == "setup-minimum-rank"
		if (!setupMode && len(args) == 2) || (setupMode && len(args) == 3) {
			n, err := strconv.Atoi(args[len(args)-1])
			if err != nil || (n != 4 && n != 8) {
				return fmt.Errorf("expected 4 or 8 clients")
			}
			clients = n
		}
		if setupMode {
			return setupMinimumRank(args[1], clients)
		}

		u, err := aggregationErrorForMode("low-rank", clients, minimumOutputRank)
		if err != nil {
			return err
		}
		cs, err := frontend.Compile(curve.ScalarField(), r1cs.NewBuilder, &minimumRankCircuit{Upper: u})
		if err != nil {
			return err
		}
		fmt.Printf("MINIMUM rank=%d terms=%d count=%d\n", rank, minimumTerms, cs.GetNbConstraints())
		return nil
	}
	if len(args) == 6 && args[0] == "prove-minimum-rank" {
		return proveMinimumRank(args[1], args[2], args[3], args[4], args[5])
	}
	if len(args) == 4 && args[0] == "init-decoder-store" {
		return initDecoderStore(args[1], args[2], args[3])
	}
	if len(args) == 2 && args[0] == "decoder-store-status" {
		return printDecoderStore(args[1], false)
	}
	if len(args) == 2 && args[0] == "decoder-store-plan" {
		return printDecoderStore(args[1], true)
	}
	if len(args) == 3 && args[0] == "open-decoder-store-round" {
		return openDecoderStoreRound(args[1], args[2])
	}
	if len(args) == 4 && args[0] == "finalize-decoder-store-round" {
		round, err := strconv.ParseUint(args[2], 10, 64)
		if err != nil || round == 0 {
			return fmt.Errorf("invalid decoder store round")
		}
		return finalizeDecoderStoreRound(args[1], round, args[3])
	}
	if len(args) == 5 && args[0] == "audit-decoder-store" {
		return auditDecoderStore(args[1], args[2], args[3], args[4])
	}
	if len(args) == 7 && args[0] == "plan-next-decoder-round" {
		return planNextDecoderRound(args[1], args[2], args[3], args[4], args[5], args[6])
	}
	if len(args) == 5 && args[0] == "verify-decoder-chain" {
		return verifyDecoderChain(args[1], args[2], args[3], args[4])
	}
	if len(args) == 8 && (args[0] == "plan-next-aggregation-round" || args[0] == "plan-next-lifted-round" || args[0] == "plan-next-reduced-round") {
		target := rank
		if args[0] == "plan-next-lifted-round" {
			target++
		} else if args[0] == "plan-next-reduced-round" {
			if rank != 5 || minimumOutputRank != 4 {
				return fmt.Errorf("reduction requires the compiled 5-to-4 profile")
			}
			target = minimumOutputRank
		}
		return planNextAggregationRound(args[1], args[2], args[3], args[4], args[5], args[6], args[7], target)
	}
	if len(args) == 7 && args[0] == "verify-aggregation-chain" {
		policy := equalWeightAggregation{args[2], args[5]}
		return verifyDecoderChainWith(args[1], args[3], args[4], args[6], policy.finalize)
	}
	if len(args) == 4 && args[0] == "decoder-next-fixture" {
		return decoderNextFixture(args[1], args[2], args[3])
	}
	if len(args) == 2 && args[0] == "decoder-round-fixture" {
		return decoderRoundFixture(args[1])
	}
	if (len(args) == 3 || len(args) == 4) && args[0] == "decoder-round-fixture" {
		count, err := strconv.Atoi(args[2])
		if err != nil {
			return fmt.Errorf("invalid fixture client count: %w", err)
		}
		steps := 0
		if len(args) == 4 {
			steps, err = strconv.Atoi(args[3])
			if err != nil {
				return fmt.Errorf("invalid fixture local step count: %w", err)
			}
		}
		return decoderRoundFixtureWithSteps(args[1], count, steps)
	}
	if len(args) == 5 && args[0] == "aggregate-decoder-round" {
		return aggregateDecoderRound(args[1], args[2], args[3], args[4])
	}
	if len(args) == 5 && args[0] == "verify-decoder-round" {
		return verifyDecoderRound(args[1], args[2], args[3], args[4])
	}
	if len(args) == 2 && args[0] == "decoder-fixture" {
		return decoderFixture(args[1])
	}
	if (len(args) == 2 || len(args) == 3) && args[0] == "setup-decoder" {
		return setupDecoder(args[1], "linked", args[2:])
	}
	if (len(args) == 3 || len(args) == 4) && args[0] == "setup-decoder-baseline" {
		if args[2] != "dense" && args[2] != "low-rank" {
			return fmt.Errorf("decoder baseline expects dense or low-rank")
		}
		return setupDecoder(args[1], "plain-"+args[2], args[3:])
	}
	if len(args) == 2 && args[0] == "decoder-constraints" {
		cs := groth16.NewCS(curve)
		if err := load(filepath.Join(args[1], "circuit.bin"), cs); err != nil {
			return err
		}
		fmt.Printf("Decoder rank=%d constraints=%d\n", rank, cs.GetNbConstraints())
		return nil
	}
	if (len(args) == 2 || len(args) == 3) && args[0] == "profile-decoder-constraints" {
		base, err := readOptionalFixedBase(args[2:])
		if err != nil {
			return err
		}
		return profileDecoderConstraints(args[1], base)
	}
	if len(args) == 6 && args[0] == "prove-decoder" {
		return proveDecoder(args[1], args[2], args[3], args[4], args[5])
	}
	if len(args) == 2 && args[0] == "serve-decoder-prover" {
		return serveDecoderProver(args[1], proveLinkedDecoderRequest)
	}
	if len(args) == 2 && args[0] == "serve-projection-prover" {
		if compactProjection {
			p, err := compactParameters()
			if err != nil {
				return err
			}
			return serveProofWorker(args[1], decodeProjectionProverRequest, p.proveCompact)
		}
		return serveProofWorker(args[1], decodeProjectionProverRequest, proveProjectionRequest)
	}
	if len(args) == 2 && args[0] == "serve-decoder-baseline" {
		return serveDecoderProver(args[1], provePlainDecoder)
	}
	if len(args) == 5 && args[0] == "verify-decoder" {
		return verifyDecoder(args[1], args[2], args[3], args[4])
	}
	if len(args) == 5 && args[0] == "verify-decoder-baseline" {
		return verifyPlainDecoder(args[1], args[2], args[3], args[4])
	}
	if (len(args) == 3 || len(args) == 4) && args[0] == "setup-projection" {
		return setupProjection(args[1], args[2], args[3:])
	}
	if len(args) == 4 && args[0] == "projection-statement" {
		return exportProjectionStatement(args[1], args[2], args[3])
	}
	if len(args) == 3 && args[0] == "projection-round-bindings" {
		return printProjectionRoundBindings(args[1], args[2])
	}
	if len(args) >= 3 && len(args) <= 5 && args[0] == "setup-aggregation-error" {
		clients := defaultAggregationClients
		outputRank := rank
		if len(args) >= 4 {
			var err error
			clients, err = strconv.Atoi(args[3])
			if err != nil {
				return fmt.Errorf("invalid aggregation client count: %w", err)
			}
		}
		if len(args) == 5 {
			var err error
			outputRank, err = strconv.Atoi(args[4])
			if err != nil {
				return fmt.Errorf("invalid aggregation output rank: %w", err)
			}
		}
		return setupAggregationError(args[1], args[2], clients, outputRank)
	}
	if (len(args) == 3 || len(args) == 4) && args[0] == "profile-aggregation-constraints" {
		clients, err := strconv.Atoi(args[2])
		if err != nil {
			return fmt.Errorf("invalid aggregation client count: %w", err)
		}
		outputRank := rank
		if len(args) == 4 {
			outputRank, err = strconv.Atoi(args[3])
			if err != nil {
				return fmt.Errorf("invalid aggregation output rank: %w", err)
			}
		}
		return profileAggregationErrorConstraints(args[1], clients, outputRank)
	}
	if len(args) >= 7 && args[0] == "plan-aggregation-error" {
		end := len(args) - 2
		return planAggregationError(args[1], args[2], args[3:end], args[end], args[end+1])
	}
	if len(args) == 5 && args[0] == "prove-aggregation-error" {
		return proveAggregationError(args[1], args[2], args[3], args[4])
	}
	if len(args) == 6 && args[0] == "bench-resident-aggregation-error" {
		repeats, err := strconv.Atoi(args[5])
		if err != nil {
			return fmt.Errorf("invalid resident sample count: %w", err)
		}
		return benchmarkResidentAggregationError(args[1], args[2], args[3], args[4], repeats)
	}
	if len(args) == 6 && args[0] == "verify-aggregation-error" {
		return verifyAggregationError(args[1], args[2], args[3], args[4], args[5])
	}
	if len(args) == 2 && args[0] == "setup" {
		return setup(args[1], &projectionCircuit{})
	}
	if len(args) == 3 && args[0] == "setup" && args[2] == "dense" {
		return setup(args[1], &projectionCircuit{Dense: true})
	}
	if len(args) == 2 && args[0] == "setup-linked" {
		if compactProjection {
			return setup(args[1], newCompactCircuit())
		}
		return setup(args[1], &linkedCircuit{})
	}
	if len(args) == 5 && args[0] == "prove-linked" {
		return proveLinked(args[1], args[2], args[3], args[4])
	}
	if len(args) == 4 && args[0] == "verify-linked" {
		return verifyLinked(args[1], args[2], args[3])
	}
	if len(args) == 5 && args[0] == "prove" {
		return prove(args[1], args[2], args[3], args[4])
	}
	if len(args) == 4 && args[0] == "verify" {
		return verify(args[1], args[2], args[3])
	}
	return fmt.Errorf("usage: zkfed-proof profile-minimum-rank [CLIENTS] | setup-minimum-rank KEYS [CLIENTS] | prove-minimum-rank KEYS PLAN WITNESS LOWER_JSON PROOF | setup-aggregation-error KEYS dense|low-rank|block-gram[:K]|adaptive|backend [CLIENTS [OUTPUT_RANK]] | profile-aggregation-constraints MODE CLIENTS [OUTPUT_RANK] | plan-aggregation-error AUDITED_RECEIPT CANDIDATE W1 W2 [W3 ...] MAX_SQUARED_RESIDUAL PLAN | prove-aggregation-error KEYS|adaptive:ROOT|backend:ROOT PLAN WITNESS PROOF | bench-resident-aggregation-error KEYS PLAN WITNESS OUTPUT_DIR SAMPLES | verify-aggregation-error VK|adaptive:ROOT|backend:ROOT AUDITED_RECEIPT PLAN CANDIDATE PROOF | setup-projection KEYS dense|low-rank|linked [BASE_JSON] | projection-statement CONTEXT WITNESS STATEMENT | projection-round-bindings BASE_JSON ADAPTER_JSON | setup KEYS [dense] | prove KEYS STATEMENT WITNESS PROOF | verify VK STATEMENT PROOF | setup-linked KEYS | prove-linked KEYS STATEMENT WITNESS BUNDLE | verify-linked VK STATEMENT BUNDLE | decoder-fixture DIR | setup-decoder KEYS [BASE_JSON] | setup-decoder-baseline KEYS dense|low-rank [BASE_JSON] | decoder-constraints KEYS | profile-decoder-constraints MODE [BASE_JSON] | prove-decoder KEYS STATEMENT WITNESS MEMBERSHIP BUNDLE | serve-projection-prover KEYS | serve-decoder-prover KEYS | serve-decoder-baseline KEYS | verify-decoder VK PLAN STATEMENT BUNDLE | verify-decoder-baseline VK PLAN STATEMENT PROOF | decoder-round-fixture DIR [CLIENTS [LOCAL_STEPS]] | aggregate-decoder-round VK ROUND SUBMISSIONS RESULT | verify-decoder-round VK ROUND SUBMISSIONS RESULT | decoder-next-fixture PREVIOUS_FIXTURE PREVIOUS_RESULT DIR | plan-next-decoder-round VK PREVIOUS_PLAN PREVIOUS_SUBMISSIONS PREVIOUS_RESULT SCHEDULE OUTPUT | plan-next-aggregation-round|plan-next-lifted-round|plan-next-reduced-round VK AGG_VK PREVIOUS_PLAN ROUND_DIR SCHEDULE MAX_SQUARED_RESIDUAL OUTPUT | verify-aggregation-chain VK AGG_VK GENESIS_PLAN CHAIN_SCHEDULE MAX_SQUARED_RESIDUAL CHAIN_DIR | verify-decoder-chain VK GENESIS_PLAN CHAIN_SCHEDULE CHAIN_DIR | init-decoder-store VK PLAN STORE | decoder-store-status STORE | decoder-store-plan STORE | open-decoder-store-round STORE SCHEDULE | finalize-decoder-store-round STORE ROUND SUBMISSIONS | audit-decoder-store VK GENESIS CHAIN_SCHEDULE STORE")
}

func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintf(os.Stderr, "%v\n", err)
		os.Exit(1)
	}
	if os.Getenv("ZKFED_PROFILE_RSS") == "1" {
		peak, err := processmetrics.PeakRSSKiB()
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		fmt.Fprintf(os.Stderr, "ZKFED_PEAK_RSS_KIB=%d\n", peak)
	}
}
