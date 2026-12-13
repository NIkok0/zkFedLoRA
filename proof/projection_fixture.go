package main

import (
	"bytes"
	"encoding/hex"
	"encoding/json"
	"fmt"
)

func printProjectionRoundBindings(basePath, adapterPath string) error {
	base, err := readOptionalFixedBase([]string{basePath})
	if err != nil {
		return err
	}
	var adapter roundAdapter
	if err := readRoundJSON(adapterPath, maxRoundAdapterJSON, &adapter); err != nil {
		return err
	}
	if !adapter.valid() {
		return fmt.Errorf("invalid initial projection adapter")
	}
	result, err := json.Marshal(map[string]string{
		"frozen_base": hexDigest(baseProjectionDigest(base)), "initial_adapter": hexDigest(adapter.digest()),
	})
	if err == nil {
		fmt.Println(string(result))
	}
	return err
}

// Export the statement for an externally computed, quantized projection witness.
// Proving still checks every arithmetic output against the committed inputs.
func exportProjectionStatement(contextPath, witnessPath, output string) error {
	context, err := readLimited(contextPath, contextSize)
	if err != nil {
		return err
	}
	if len(context) != contextSize {
		return fmt.Errorf("projection context must be %d bytes", contextSize)
	}
	var input privateInputs
	if err := readRoundJSON(witnessPath, maxPrivateWitnessJSON, &input); err != nil {
		return err
	}
	salt, err := hex.DecodeString(input.Salt)
	if err != nil || len(salt) != 32 {
		return fmt.Errorf("projection witness salt must encode 32 bytes")
	}
	if err := validateFixedBase(input.Base); err != nil {
		return err
	}
	if !(roundAdapter{input.A, input.B}).valid() || !(roundAdapter{input.FinalA, input.FinalB}).valid() ||
		len(input.X) != batch*inputWidth || len(input.G) != batch*outputWidth {
		return fmt.Errorf("invalid projection witness shape or adapter range")
	}
	return save(output, bytes.NewReader(encodeFixtureStep(context, input, salt)))
}

func setupProjection(directory, mode string, paths []string) error {
	base, err := readOptionalFixedBase(paths)
	if err != nil {
		return err
	}
	step := projectionCircuit{FixedBase: base, Dense: mode == "dense"}
	switch mode {
	case "linked":
		if compactProjection {
			c := newCompactCircuit()
			c.Step = step
			return setup(directory, c)
		}
		return setup(directory, &linkedCircuit{Step: step})
	case "dense", "low-rank":
		return setup(directory, &step)
	default:
		return fmt.Errorf("unknown projection circuit mode %q", mode)
	}
}
