package main

import (
	"encoding/json"
	"fmt"

	"github.com/consensys/gnark/frontend"
)

func validateFixedBase(base []int64) error {
	if len(base) != inputWidth*outputWidth {
		return fmt.Errorf("frozen base must contain %d entries in row-major order", inputWidth*outputWidth)
	}
	for i, value := range base {
		if value < -(1<<(valueBits-1)) || value >= 1<<(valueBits-1) {
			return fmt.Errorf("frozen base entry %d is outside the signed %d-bit range", i, valueBits)
		}
	}
	return nil
}

func readOptionalFixedBase(paths []string) ([]int64, error) {
	if len(paths) == 0 {
		return nil, nil
	}
	data, err := readLimited(paths[0], int64(32+16*inputWidth*outputWidth))
	if err != nil {
		return nil, err
	}
	var entries []*int64
	if err := json.Unmarshal(data, &entries); err != nil {
		return nil, fmt.Errorf("decode frozen base: %w", err)
	}
	base := make([]int64, len(entries))
	for i, value := range entries {
		if value == nil {
			return nil, fmt.Errorf("frozen base entry %d must be an integer", i)
		}
		base[i] = *value
	}
	if err := validateFixedBase(base); err != nil {
		return nil, err
	}
	return base, nil
}

func decoderSetupCircuit(mode string, base []int64) (frontend.Circuit, error) {
	step := projectionCircuit{Dense: mode == "plain-dense", FixedBase: base}
	switch mode {
	case "linked":
		return &decoderCircuit{Linked: linkedCircuit{Step: step}}, nil
	case "plain-dense", "plain-low-rank":
		return &plainDecoderCircuit{Step: step}, nil
	default:
		return nil, fmt.Errorf("unknown decoder circuit mode %q", mode)
	}
}

func setupDecoder(directory, mode string, paths []string) error {
	base, err := readOptionalFixedBase(paths)
	if err != nil {
		return err
	}
	circuit, err := decoderSetupCircuit(mode, base)
	if err != nil {
		return err
	}
	return setup(directory, circuit)
}
