package main

import (
	"bytes"
	"fmt"
)

func proveDecoder(keys, statementPath, witnessPath, membershipPath, bundlePath string) error {
	statement, err := readDecoderStatement(statementPath)
	if err != nil {
		return err
	}
	step, err := privateAssignment(statement.Step, witnessPath)
	if err != nil {
		return err
	}
	membership, err := readDecoderMembership(membershipPath)
	if err != nil {
		return err
	}
	salt, err := decodeField(membership.Salt)
	if err != nil {
		return err
	}
	_, trace, err := decoderReference(membership.Tokens, step.Y[:])
	if err != nil {
		return err
	}
	if len(trace) != decoderTraceSize {
		return fmt.Errorf("incorrect decoder trace length")
	}
	system, err := linkedMatrixSystem()
	if err != nil {
		return err
	}
	bundle, linked, err := linkedWitness(statement.bytes(), step, system)
	if err != nil {
		return err
	}
	assignment := decoderCircuit{Linked: linked, Root: statement.Root, Slot: statement.Slot, LeafSalt: salt}
	copy(assignment.Trace[:], trace)
	for i, token := range membership.Tokens {
		assignment.Tokens[i] = token
	}
	for i, encoded := range membership.Siblings {
		sibling, err := decodeField(encoded)
		if err != nil {
			return err
		}
		assignment.Siblings[i] = sibling
	}
	return writeLinked(keys, bundlePath, &bundle, &assignment)
}

func verifyDecoder(key, planPath, statementPath, bundlePath string) error {
	statement, err := readDecoderStatement(statementPath)
	if err != nil {
		return err
	}
	expected, err := readLimited(planPath, int64(decoderPlanSize))
	if err != nil {
		return err
	}
	if !bytes.Equal(expected, statement.plan()) {
		return fmt.Errorf("decoder statement does not match the authorized dataset, schedule, or model snapshot")
	}
	raw, err := readLimited(bundlePath, int64(maxLinkedBytes))
	if err != nil {
		return err
	}
	bundle, err := decodeLinked(raw)
	if err != nil {
		return err
	}
	linked, err := bundle.checkedPublic(statement.bytes(), statement.Step)
	if err != nil {
		return err
	}
	public := decoderCircuit{Linked: linked, Root: statement.Root, Slot: statement.Slot}
	if err := verifyGroth16(key, &public, bundle.ArithmeticProof); err != nil {
		return fmt.Errorf("invalid decoder training proof: %w", err)
	}
	digest := hashNative("decoder-statement", statement.bytes())
	fmt.Printf("ACCEPT DECODER %x (matrix=%d bytes, arithmetic=%d bytes, bundle=%d bytes)\n",
		digest, len(bundle.MatrixProof), len(bundle.ArithmeticProof), len(raw))
	return nil
}
