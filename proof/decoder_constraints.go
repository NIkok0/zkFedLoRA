package main

import (
	"errors"
	"fmt"
	"math/big"

	"github.com/consensys/gnark/constraint"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
)

type constraintCheckpointKey struct{}

type constraintCheckpoint struct {
	stage   string
	reached bool
}

var errConstraintCheckpoint = errors.New("constraint profile reached its checkpoint")

func checkpointConstraints(api frontend.API, stage string) error {
	store, ok := api.Compiler().(interface{ GetKeyValue(any) any })
	if ok {
		stop, ok := store.GetKeyValue(constraintCheckpointKey{}).(*constraintCheckpoint)
		if ok && stop.stage == stage {
			stop.reached = true
			return errConstraintCheckpoint
		}
	}
	return nil
}

func compileDecoderPrefix(circuit frontend.Circuit, stage string) (int, error) {
	if stage == "" {
		cs, err := frontend.Compile(curve.ScalarField(), r1cs.NewBuilder, circuit)
		if err != nil {
			return 0, err
		}
		return cs.GetNbConstraints(), nil
	}
	stop := &constraintCheckpoint{stage: stage}
	build := func(field *big.Int, config frontend.CompileConfig) (frontend.Builder[constraint.U64], error) {
		b, err := r1cs.NewBuilder[constraint.U64](field, config)
		if err != nil {
			return nil, err
		}
		store, ok := b.(interface{ SetKeyValue(any, any) })
		if !ok {
			return nil, fmt.Errorf("R1CS compiler does not support profiling checkpoints")
		}
		store.SetKeyValue(constraintCheckpointKey{}, stop)
		return b, nil
	}
	// Prefixes leave inputs unused. The normal circuit is compiled strictly.
	cs, err := frontend.Compile(curve.ScalarField(), build, circuit, frontend.IgnoreUnconstrainedInputs())
	if err != nil {
		return 0, err
	}
	if !stop.reached {
		return 0, fmt.Errorf("unreached constraint checkpoint %q", stage)
	}
	return cs.GetNbConstraints(), nil
}

func profileDecoderConstraints(mode string) error {
	var makeCircuit func() frontend.Circuit
	stages := []string{"projection_products", "q16_rescale_and_sgd", "statement_hash_and_encoding"}
	switch mode {
	case "linked":
		makeCircuit = func() frontend.Circuit { return &decoderCircuit{} }
		stages = append(stages, "trace_hash_and_batch", "mask_hash", "bridge_response")
	case "plain-low-rank", "plain-dense":
		makeCircuit = func() frontend.Circuit {
			return &plainDecoderCircuit{Step: projectionCircuit{Dense: mode == "plain-dense"}}
		}
	default:
		return fmt.Errorf("unknown decoder constraint profile %q", mode)
	}
	stages = append(stages, "merkle_membership", "decoder_training")
	previous := 0
	for i, stage := range stages {
		cutoff := stage
		if i == len(stages)-1 {
			cutoff = ""
		}
		cumulative, err := compileDecoderPrefix(makeCircuit(), cutoff)
		if err != nil {
			return fmt.Errorf("compile through %s: %w", stage, err)
		}
		if cumulative < previous {
			return fmt.Errorf("constraint count decreased after %s", stage)
		}
		fmt.Printf("CONSTRAINTS,%d,%d,%d,%s,%s,%d,%d\n",
			inputWidth, outputWidth, rank, mode, stage, cumulative-previous, cumulative)
		previous = cumulative
	}
	return nil
}
