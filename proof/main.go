package main

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"io"
	"os"
	"path/filepath"

	"github.com/consensys/gnark-crypto/ecc"
	curveEncoding "github.com/consensys/gnark-crypto/ecc/bn254"
	"github.com/consensys/gnark/backend/groth16"
	bn254Groth16 "github.com/consensys/gnark/backend/groth16/bn254"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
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

func setup(directory string, dense bool) error {
	if err := os.Mkdir(directory, 0700); err != nil {
		return err
	}
	cs, err := frontend.Compile(curve.ScalarField(), r1cs.NewBuilder, &projectionCircuit{Dense: dense})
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
	witness, err := frontend.NewWitness(&assignment, curve.ScalarField())
	if err != nil {
		return err
	}
	cs := groth16.NewCS(curve)
	if err := load(filepath.Join(directory, "circuit.bin"), cs); err != nil {
		return err
	}
	pk := groth16.NewProvingKey(curve)
	if err := load(filepath.Join(directory, "pk.bin"), pk); err != nil {
		return err
	}
	proof, err := groth16.Prove(cs, pk, witness)
	if err != nil {
		return err
	}
	return save(proofPath, proof)
}

func verify(keyPath, statementPath, proofPath string) error {
	statement, err := readStatement(statementPath)
	if err != nil {
		return err
	}
	assignment := publicAssignment(statement)
	public, err := frontend.NewWitness(&assignment, curve.ScalarField(), frontend.PublicOnly())
	if err != nil {
		return err
	}
	vk := groth16.NewVerifyingKey(curve)
	if err := load(keyPath, vk); err != nil {
		return err
	}
	encoded, err := readLimited(proofPath, 4096)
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
	if err := groth16.Verify(proof, vk, public); err != nil {
		return err
	}
	digest := hashNative("step-statement", statement)
	fmt.Printf("ACCEPT %x\n", digest)
	return nil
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
	if len(args) == 2 && args[0] == "setup" {
		return setup(args[1], false)
	}
	if len(args) == 3 && args[0] == "setup" && args[2] == "dense" {
		return setup(args[1], true)
	}
	if len(args) == 5 && args[0] == "prove" {
		return prove(args[1], args[2], args[3], args[4])
	}
	if len(args) == 4 && args[0] == "verify" {
		return verify(args[1], args[2], args[3])
	}
	return fmt.Errorf("usage: zkfed-proof setup KEYS [dense] | prove KEYS STATEMENT WITNESS PROOF | verify VK STATEMENT PROOF")
}

func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintf(os.Stderr, "%v\n", err)
		os.Exit(1)
	}
}
