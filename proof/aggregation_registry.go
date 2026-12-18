package main

import (
	"bytes"
	"crypto/sha256"
	"fmt"
	"os"
	"path/filepath"

	"github.com/consensys/gnark/backend/groth16"
)

// The verifier provisions the index independently of the proof sender.
// Only the ID and vk hash in this trusted index and vk.bin are needed for verification.
type aggregationPin struct {
	ID   string `json:"circuit_id"`
	Hash string `json:"vk_sha256"`
}

func registerAggregation(root string, c *aggregationErrorCircuit) error {
	if root == "" {
		return fmt.Errorf("empty registry root")
	}
	if err := os.MkdirAll(root, 0700); err != nil {
		return err
	}
	id := aggregationID(c)
	dir := filepath.Join(root, id)
	if err := setup(dir, c); err != nil {
		return err
	}
	raw, err := readLimited(filepath.Join(dir, "vk.bin"), 1<<20)
	if err != nil {
		return err
	}
	pin := aggregationPin{id, fmt.Sprintf("%x", sha256.Sum256(raw))}
	if err := saveFixtureJSON(dir+".json", pin); err != nil {
		return err
	}
	fmt.Printf("REGISTER %s vk_sha256=%s\n", id, pin.Hash)
	return nil
}

const adaptivePrefix = "adaptive:"

func adaptiveKeys(spec string, c *aggregationErrorCircuit) (string, []byte, error) {
	root, selected, err := registeredCircuit(spec, len(c.Clients), len(c.Candidate.A)/outputWidth)
	if err != nil {
		return "", nil, err
	}
	c.LowRank = selected.LowRank
	id := aggregationID(c)
	dir := filepath.Join(root, id)
	var pin aggregationPin
	if err := readRoundJSON(dir+".json", 1024, &pin); err != nil {
		return "", nil, err
	}
	raw, err := readLimited(filepath.Join(dir, "vk.bin"), 1<<20)
	if err != nil {
		return "", nil, err
	}
	if pin.ID != id || pin.Hash != fmt.Sprintf("%x", sha256.Sum256(raw)) {
		return "", nil, fmt.Errorf("aggregation registry mismatch for %s", id)
	}
	return dir, raw, nil
}

func verifyAggregationKey(spec string, c *aggregationErrorCircuit, proof []byte) error {
	if !registrySpec(spec) {
		return verifyGroth16(spec, c, proof)
	}
	_, raw, err := adaptiveKeys(spec, c)
	if err != nil {
		return err
	}
	vk := groth16.NewVerifyingKey(curve)
	reader := bytes.NewReader(raw)
	if _, err := vk.ReadFrom(reader); err != nil {
		return err
	}
	if reader.Len() != 0 {
		return fmt.Errorf("trailing verification key data")
	}
	return verifyGroth16WithKey(vk, c, proof)
}

func aggregationID(c *aggregationErrorCircuit) string {
	mode := "dense"
	if c.LowRank {
		mode = "low-rank"
	}
	return fmt.Sprintf("agg-v1-%dx%d-r%d-o%d-c%d-%s", inputWidth, outputWidth, rank, len(c.Candidate.A)/outputWidth, len(c.Clients), mode)
}
