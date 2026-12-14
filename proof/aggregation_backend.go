package main

import (
	"fmt"
	"path/filepath"
	"strings"
)

// A trusted, offline calibration exports decisions for specific public shapes.
// The verifier uses its own copy, never a path or mode supplied by the proof.
const backendPrefix = "backend:"
const backendVersion = "zkfedlora/bn254-groth16-cost/v1"

type aggregationBackendPolicy struct {
	Version string            `json:"version"`
	Modes   map[string]string `json:"modes"`
}

func registrySpec(spec string) bool {
	return strings.HasPrefix(spec, adaptivePrefix) || strings.HasPrefix(spec, backendPrefix)
}

func backendShape(n, out int) string {
	return fmt.Sprintf("%dx%d-r%d-o%d-c%d", inputWidth, outputWidth, rank, out, n)
}

func registeredCircuit(spec string, n, out int) (string, aggregationErrorCircuit, error) {
	root, ok := strings.CutPrefix(spec, adaptivePrefix)
	mode := "adaptive"
	if !ok {
		root, ok = strings.CutPrefix(spec, backendPrefix)
		if !ok || root == "" {
			return "", aggregationErrorCircuit{}, fmt.Errorf("expected backend:ROOT or adaptive:ROOT")
		}
		var policy aggregationBackendPolicy
		if err := readRoundJSON(filepath.Join(root, "policy.json"), 1<<20, &policy); err != nil {
			return "", aggregationErrorCircuit{}, err
		}
		mode = policy.Modes[backendShape(n, out)]
		if policy.Version != backendVersion || (mode != "dense" && mode != "low-rank") {
			return "", aggregationErrorCircuit{}, fmt.Errorf("missing or invalid backend policy for %s", backendShape(n, out))
		}
	}
	if root == "" {
		return "", aggregationErrorCircuit{}, fmt.Errorf("empty registry root")
	}
	c, err := aggregationErrorForMode(mode, n, out)
	return root, c, err
}
