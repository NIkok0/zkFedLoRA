package main

import (
	"path/filepath"
	"testing"

	"github.com/consensys/gnark/constraint"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
)

func TestFixedBaseRestrictsProjectionToSetupWeights(t *testing.T) {
	temp := t.TempDir()
	original := filepath.Join(temp, "original")
	if err := decoderFixture(original); err != nil {
		t.Fatal(err)
	}
	read := func(path string) (decoderStatement, projectionCircuit) {
		t.Helper()
		statement, assignment, err := readDecoderAssignment(filepath.Join(path, "statement.bin"),
			filepath.Join(path, "witness.json"), filepath.Join(path, "membership.json"))
		if err != nil {
			t.Fatal(err)
		}
		return statement, assignment.Linked.Step
	}
	statement, valid := read(original)
	membership, err := readDecoderMembership(filepath.Join(original, "membership.json"))
	if err != nil {
		t.Fatal(err)
	}
	wrongBase := demoBase()
	wrongBase[0]++
	alternate := filepath.Join(temp, "alternate")
	context := statement.Step[len(statementPrefix) : len(statementPrefix)+contextSize]
	if _, err := writeDecoderStepFixture(alternate, statement.Root, membership, int(statement.Slot),
		context, wrongBase, demoInitialAdapter()); err != nil {
		t.Fatal(err)
	}
	_, other := read(alternate)

	compile := func(base []int64) constraint.ConstraintSystem {
		t.Helper()
		cs, err := frontend.Compile(curve.ScalarField(), r1cs.NewBuilder, &projectionCircuit{FixedBase: base})
		if err != nil {
			t.Fatal(err)
		}
		return cs
	}
	solve := func(cs constraint.ConstraintSystem, step projectionCircuit) error {
		t.Helper()
		witness, err := frontend.NewWitness(&step, curve.ScalarField())
		if err != nil {
			t.Fatal(err)
		}
		_, err = cs.Solve(witness)
		return err
	}
	variable, fixed := compile(nil), compile(demoBase())
	if err := solve(variable, other); err != nil {
		t.Fatalf("generic circuit rejected the internally consistent alternate base: %v", err)
	}
	if err := solve(fixed, valid); err != nil {
		t.Fatalf("specialized circuit rejected its own base: %v", err)
	}
	if err := solve(fixed, other); err == nil {
		t.Fatal("specialized circuit accepted the alternate base")
	}
	forgedBytes := append([]byte(nil), statement.Step...)
	start := len(statementPrefix) + contextSize + 32
	digest := baseProjectionDigest(wrongBase)
	copy(forgedBytes[start:start+32], digest[:])
	forged, err := publicAssignment(forgedBytes)
	if err != nil {
		t.Fatal(err)
	}
	valid.StatementHash = forged.StatementHash
	if err := solve(fixed, valid); err == nil {
		t.Fatal("specialized circuit accepted a different public base digest")
	}
}
