package main

import (
	"bufio"
	"encoding/json"
	"errors"
	"os"

	"github.com/consensys/gnark/logger"
)

type decoderProverRequest struct {
	Statement  string `json:"statement"`
	Witness    string `json:"witness"`
	Membership string `json:"membership"`
	Bundle     string `json:"bundle"`
	Variant    string `json:"variant,omitempty"`
}

type decoderProverResponse struct {
	Ready bool   `json:"ready,omitempty"`
	OK    bool   `json:"ok,omitempty"`
	Error string `json:"error,omitempty"`
}

// serveDecoderProver owns one proving key and processes requests serially over
// private pipes inherited from the local client.
func serveDecoderProver(keys string, handle func(decoderProverRequest, proveDecoderArithmetic) error) error {
	return serveProofWorker(keys, decodeDecoderProverRequest, handle)
}

func serveProofWorker(keys string, decode func([]byte) (decoderProverRequest, error),
	handle func(decoderProverRequest, proveDecoderArithmetic) error,
) error {
	logger.SetOutput(os.Stderr)
	prover, err := loadGroth16Prover(keys, nil)
	if err != nil {
		return err
	}
	output := json.NewEncoder(os.Stdout)
	if err := output.Encode(decoderProverResponse{Ready: true}); err != nil {
		return err
	}
	input := bufio.NewScanner(os.Stdin)
	for input.Scan() {
		request, err := decode(input.Bytes())
		if err == nil {
			err = handle(request, prover.proveAssignment)
		}
		response := decoderProverResponse{OK: err == nil}
		if err != nil {
			response.Error = err.Error()
		}
		if err := output.Encode(response); err != nil {
			return err
		}
	}
	return input.Err()
}

func decodeProjectionProverRequest(line []byte) (decoderProverRequest, error) {
	var req decoderProverRequest
	if err := decodeRoundJSON(line, &req); err != nil {
		return req, err
	}
	if req.Statement == "" || req.Witness == "" || req.Bundle == "" || req.Membership != "" || req.Variant != "" {
		return req, errors.New("projection request requires only statement, witness and bundle paths")
	}
	return req, nil
}

func proveProjectionRequest(req decoderProverRequest, prove proveDecoderArithmetic) error {
	return proveLinkedWith(req.Statement, req.Witness, req.Bundle, prove)
}

func decodeDecoderProverRequest(line []byte) (decoderProverRequest, error) {
	var req decoderProverRequest
	if err := decodeRoundJSON(line, &req); err != nil {
		return req, err
	}
	if req.Statement == "" || req.Witness == "" || req.Membership == "" || req.Bundle == "" {
		return req, errors.New("decoder request requires statement, witness, membership and bundle paths")
	}
	return req, nil
}

func proveLinkedDecoderRequest(req decoderProverRequest, prove proveDecoderArithmetic) error {
	return proveDecoderWith(req.Statement, req.Witness, req.Membership, req.Bundle, req.Variant, prove)
}
