package main

import (
	"bytes"
	"fmt"

	"zkfedlora/proof/opening"
)

func compactParameters() (linkedVerificationParameters, error) {
	system, err := opening.NewFoldedLayout(opening.RankLayout{Tokens: batch, Width: bridgeWidth, Rank: openingRows, Blocks: []int{openingRows}})
	if err != nil {
		return linkedVerificationParameters{}, err
	}
	return newLinkedVerificationParameters(system)
}

// Keep only public bases and the proving key across requests. All openings,
// challenges and the arithmetic assignment belong to the current step.
func (p linkedVerificationParameters) proveCompact(req decoderProverRequest, prove proveDecoderArithmetic) error {
	statement, err := readStatement(req.Statement)
	if err != nil {
		return err
	}
	step, err := privateAssignment(statement, req.Witness)
	if err != nil {
		return err
	}
	b, l, err := linkedWitness(statement, step, p.matrix)
	if err != nil {
		return err
	}
	response, err := b.compactResponse(statement, p)
	if err != nil {
		return err
	}
	c, err := b.verifyCompact(statement, p, response)
	if err != nil {
		return err
	}
	c.Step, c.TraceSalt, c.MaskSalt, c.Mask = step, l.TraceSalt, l.MaskSalt, l.Mask
	c.DeltaY, c.DeltaX, c.RawGradA, c.RawGradB = l.DeltaY, l.DeltaX, l.RawGradA, l.RawGradB
	proof, err := prove(c, nil)
	if err != nil {
		return err
	}
	var buf bytes.Buffer
	if _, err = proof.WriteTo(&buf); err != nil {
		return err
	}
	b.ArithmeticProof = buf.Bytes()
	raw, err := b.encodeCompact(response)
	if err != nil {
		return err
	}
	return save(req.Bundle, bytes.NewReader(raw))
}

func verifyCompactFile(keyPath string, statement, raw []byte) error {
	vk, err := loadGroth16Key(keyPath)
	if err != nil {
		return err
	}
	p, err := compactParameters()
	if err != nil {
		return err
	}
	if err := checkCompactProjection(vk, statement, raw, p); err != nil {
		return err
	}
	fmt.Printf("ACCEPT COMPACT %x (bundle=%d bytes)\n", hashNative("step-statement", statement), len(raw))
	return nil
}
