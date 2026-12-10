package main

import (
	"errors"
	"fmt"

	"github.com/consensys/gnark/frontend"
)

// plainDecoderCircuit proves the same decoder step inside one Groth16 circuit.
type plainDecoderCircuit struct {
	Step     projectionCircuit
	Root     frontend.Variable `gnark:",public"`
	Slot     frontend.Variable `gnark:",public"`
	Tokens   [decoderTokens]frontend.Variable
	LeafSalt frontend.Variable
	Siblings [decoderTreeDepth]frontend.Variable
	Trace    [decoderTraceSize]frontend.Variable
}

func (c *plainDecoderCircuit) Define(api frontend.API) (err error) {
	defer func() {
		if errors.Is(err, errConstraintCheckpoint) {
			err = nil
		}
	}()
	if err := c.Step.Define(api); err != nil {
		return err
	}
	decoder := decoderCircuit{
		Root: c.Root, Slot: c.Slot, Tokens: c.Tokens, LeafSalt: c.LeafSalt,
		Siblings: c.Siblings, Trace: c.Trace,
	}
	return decoder.defineBatchTraining(api, &c.Step)
}

func provePlainDecoder(req decoderProverRequest, prove proveDecoderArithmetic) error {
	if req.Variant != "" {
		return fmt.Errorf("plain decoder matrix policy is fixed at setup")
	}
	profile := startDecoderProfile()
	_, assignment, err := readDecoderAssignment(req.Statement, req.Witness, req.Membership)
	if err != nil {
		return err
	}
	plain := plainDecoderCircuit{
		Step: assignment.Linked.Step, Root: assignment.Root, Slot: assignment.Slot,
		Tokens: assignment.Tokens, LeafSalt: assignment.LeafSalt, Siblings: assignment.Siblings,
		Trace: assignment.Trace,
	}
	profile.lap("decoder_witness_and_parameters_ms")
	proof, err := prove(&plain, profile)
	if err != nil {
		return err
	}
	if err := save(req.Bundle, proof); err != nil {
		return err
	}
	profile.lap("bundle_write_ms")
	return profile.report()
}

func verifyPlainDecoder(key, planPath, statementPath, proofPath string) error {
	statement, err := authorizedDecoderStatement(planPath, statementPath)
	if err != nil {
		return err
	}
	raw, err := readLimited(proofPath, maxArithmeticProof)
	if err != nil {
		return err
	}
	step, err := publicAssignment(statement.Step)
	if err != nil {
		return err
	}
	assignment := plainDecoderCircuit{Step: step, Root: statement.Root, Slot: statement.Slot}
	if err := verifyGroth16(key, &assignment, raw); err != nil {
		return fmt.Errorf("invalid plain decoder proof: %w", err)
	}
	printDecoderAcceptance(statement, 0, len(raw), len(raw))
	return nil
}
