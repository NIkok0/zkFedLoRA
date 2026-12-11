package main

import (
	"bytes"
	"fmt"
	"os"

	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/frontend"

	"zkfedlora/proof/opening"
)

func decoderMatrixSystem(variant string) (*opening.MatrixProofSystem, error) {
	if variant == "" {
		variant = os.Getenv("ZKFED_DECODER_MATRIX")
	}
	if variant == "" {
		variant = "low-rank-batched"
	}
	config, err := opening.MatrixConfigForVariant(batch, bridgeWidth, rank, variant)
	if err != nil {
		return nil, err
	}
	return opening.NewMatrixProofSystem(config)
}

func proveDecoder(keys, statementPath, witnessPath, membershipPath, bundlePath string) error {
	return proveDecoderWith(statementPath, witnessPath, membershipPath, bundlePath, "",
		func(assignment frontend.Circuit, profile *decoderProfile) (groth16.Proof, error) {
			return proveGroth16Profiled(keys, assignment, profile)
		})
}

type proveDecoderArithmetic func(frontend.Circuit, *decoderProfile) (groth16.Proof, error)

func proveDecoderWith(statementPath, witnessPath, membershipPath, bundlePath, variant string, prove proveDecoderArithmetic) error {
	profile := startDecoderProfile()
	statement, assignment, err := readDecoderAssignment(statementPath, witnessPath, membershipPath)
	if err != nil {
		return err
	}
	system, err := decoderMatrixSystem(variant)
	if err != nil {
		return err
	}
	profile.lap("decoder_witness_and_parameters_ms")
	bundle, linked, err := linkedWitnessProfiled(statement.bytes(), assignment.Linked.Step, system, profile)
	if err != nil {
		return err
	}
	assignment.Linked = linked
	profile.lap("bridge_and_decoder_assignment_ms")
	proof, err := prove(&assignment, profile)
	if err != nil {
		return err
	}
	if err := saveLinkedProof(bundlePath, &bundle, proof); err != nil {
		return err
	}
	profile.lap("bundle_write_ms")
	return profile.report()
}

func readDecoderAssignment(statementPath, witnessPath, membershipPath string) (decoderStatement, decoderCircuit, error) {
	var assignment decoderCircuit
	statement, err := readDecoderStatement(statementPath)
	if err != nil {
		return statement, assignment, err
	}
	step, err := privateAssignment(statement.Step, witnessPath)
	if err != nil {
		return statement, assignment, err
	}
	membership, err := readDecoderMembership(membershipPath)
	if err != nil {
		return statement, assignment, err
	}
	salt, err := decodeField(membership.Salt)
	if err != nil {
		return statement, assignment, err
	}
	_, trace, err := decoderReference(membership.Tokens, step.Y[:])
	if err != nil {
		return statement, assignment, err
	}
	if len(trace) != decoderTraceSize {
		return statement, assignment, fmt.Errorf("incorrect decoder trace length")
	}
	assignment.Root, assignment.Slot, assignment.LeafSalt = statement.Root, statement.Slot, salt
	assignment.Linked.Step = step
	copy(assignment.Trace[:], trace)
	for i, token := range membership.Tokens {
		assignment.Tokens[i] = token
	}
	for i, encoded := range membership.Siblings {
		sibling, err := decodeField(encoded)
		if err != nil {
			return statement, assignment, err
		}
		assignment.Siblings[i] = sibling
	}
	return statement, assignment, nil
}

func authorizedDecoderStatement(planPath, statementPath string) (decoderStatement, error) {
	statement, err := readDecoderStatement(statementPath)
	if err != nil {
		return statement, err
	}
	expected, err := readLimited(planPath, int64(decoderPlanSize))
	if err != nil {
		return statement, err
	}
	if !bytes.Equal(expected, statement.plan()) {
		return statement, fmt.Errorf("decoder statement does not match the authorized dataset, schedule, or model snapshot")
	}
	return statement, nil
}

func verifyDecoder(key, planPath, statementPath, bundlePath string) error {
	statement, err := authorizedDecoderStatement(planPath, statementPath)
	if err != nil {
		return err
	}
	raw, err := readLimited(bundlePath, int64(maxLinkedBytes))
	if err != nil {
		return err
	}
	vk, err := loadGroth16Key(key)
	if err != nil {
		return err
	}
	bundle, err := checkDecoderBundle(vk, statement, raw, decoderVerificationParameters)
	if err != nil {
		return err
	}
	printDecoderAcceptance(statement, len(bundle.MatrixProof), len(bundle.ArithmeticProof), len(raw))
	return nil
}

func printDecoderAcceptance(statement decoderStatement, matrixBytes, arithmeticBytes, bundleBytes int) {
	digest := hashNative("decoder-statement", statement.bytes())
	fmt.Printf("ACCEPT DECODER %x (matrix=%d bytes, arithmetic=%d bytes, bundle=%d bytes)\n",
		digest, matrixBytes, arithmeticBytes, bundleBytes)
}

func decoderVerificationParameters() (linkedVerificationParameters, error) {
	system, err := decoderMatrixSystem("")
	if err != nil {
		return linkedVerificationParameters{}, err
	}
	return newLinkedVerificationParameters(system)
}

func checkDecoderBundle(vk groth16.VerifyingKey, statement decoderStatement, raw []byte,
	loadParameters func() (linkedVerificationParameters, error),
) (linkedBundle, error) {
	bundle, err := decodeLinked(raw)
	if err != nil {
		return bundle, err
	}
	parameters, err := loadParameters()
	if err != nil {
		return bundle, err
	}
	linked, err := bundle.checkedPublicWith(parameters, statement.bytes(), statement.Step)
	if err != nil {
		return bundle, err
	}
	public := decoderCircuit{Linked: linked, Root: statement.Root, Slot: statement.Slot}
	if err := verifyGroth16WithKey(vk, &public, bundle.ArithmeticProof); err != nil {
		return bundle, fmt.Errorf("invalid decoder training proof: %w", err)
	}
	return bundle, nil
}
