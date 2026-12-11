package main

import (
	"bytes"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"

	"github.com/consensys/gnark/frontend"
)

const (
	statementSize = len(statementPrefix) + contextSize + 5*32
	witnessValues = inputWidth*outputWidth + 3*rank*(inputWidth+outputWidth) + 2*batch*(inputWidth+outputWidth)
	// Allow signed int64 JSON entries and indentation within a shape-dependent cap.
	maxPrivateWitnessJSON = max(16*1024, 1024+32*witnessValues)
)

type privateInputs struct {
	Salt   string  `json:"salt"`
	Base   []int64 `json:"base"`
	A      []int64 `json:"a"`
	B      []int64 `json:"b"`
	X      []int64 `json:"x"`
	G      []int64 `json:"g"`
	Y      []int64 `json:"y"`
	GradA  []int64 `json:"grad_a"`
	GradB  []int64 `json:"grad_b"`
	GradX  []int64 `json:"grad_x"`
	FinalA []int64 `json:"final_a"`
	FinalB []int64 `json:"final_b"`
}

func readLimited(path string, limit int64) ([]byte, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()
	data, err := io.ReadAll(io.LimitReader(file, limit+1))
	if err != nil {
		return nil, err
	}
	if int64(len(data)) > limit {
		return nil, fmt.Errorf("%s exceeds size limit", path)
	}
	return data, nil
}

func readStatement(path string) ([]byte, error) {
	data, err := readLimited(path, int64(statementSize))
	if err != nil {
		return nil, err
	}
	return data, validateStatement(data)
}

func validateStatement(data []byte) error {
	if len(data) != statementSize || !bytes.HasPrefix(data, []byte(statementPrefix)) {
		return fmt.Errorf("incompatible step statement")
	}
	configHash := hashNative("unit-scale-centered-sgd", configEncoding())
	start := len(statementPrefix) + contextSize
	if !bytes.Equal(data[start:start+32], configHash[:]) {
		return fmt.Errorf("statement uses a different arithmetic configuration")
	}
	if poseidonStatements {
		_, err := poseidonStatementValues(data)
		return err
	}
	return nil
}

func privateAssignment(statement []byte, witnessPath string) (projectionCircuit, error) {
	assignment, err := publicAssignment(statement)
	if err != nil {
		return assignment, err
	}
	data, err := readLimited(witnessPath, maxPrivateWitnessJSON)
	if err != nil {
		return assignment, err
	}
	var inputs privateInputs
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&inputs); err != nil {
		return assignment, err
	}
	if err := decoder.Decode(new(json.RawMessage)); err != io.EOF {
		return assignment, fmt.Errorf("unexpected data after private witness")
	}
	salt, err := hex.DecodeString(inputs.Salt)
	if err != nil || len(salt) != len(assignment.Salt) {
		return assignment, fmt.Errorf("witness salt must encode exactly 32 bytes")
	}
	for i, value := range salt {
		assignment.Salt[i] = value
	}
	for i, value := range statement[len(statementPrefix) : len(statementPrefix)+contextSize] {
		assignment.Context[i] = value
	}
	tensors := []struct {
		name        string
		destination []frontend.Variable
		source      []int64
	}{
		{"base", assignment.Base[:], inputs.Base},
		{"a", assignment.A[:], inputs.A},
		{"b", assignment.B[:], inputs.B},
		{"x", assignment.X[:], inputs.X},
		{"g", assignment.G[:], inputs.G},
		{"y", assignment.Y[:], inputs.Y},
		{"grad_a", assignment.GradA[:], inputs.GradA},
		{"grad_b", assignment.GradB[:], inputs.GradB},
		{"grad_x", assignment.GradX[:], inputs.GradX},
		{"final_a", assignment.FinalA[:], inputs.FinalA},
		{"final_b", assignment.FinalB[:], inputs.FinalB},
	}
	for _, t := range tensors {
		if len(t.source) != len(t.destination) {
			return assignment, fmt.Errorf("invalid entry count for %s", t.name)
		}
		for i, value := range t.source {
			t.destination[i] = value
		}
	}
	return assignment, nil
}
