//go:build zkfed_reuse_statement && (zkfed_poseidon_statement || zkfed_packed_statement)

package main

import (
	"path/filepath"
	"testing"

	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
)

func TestReusedBridgeChecksStatementInputAndAdapterDigests(t *testing.T) {
	fixture := filepath.Join(t.TempDir(), "fixture")
	if err := decoderFixture(fixture); err != nil {
		t.Fatal(err)
	}
	statement, assignment, err := readDecoderAssignment(filepath.Join(fixture, "statement.bin"),
		filepath.Join(fixture, "witness.json"), filepath.Join(fixture, "membership.json"))
	if err != nil {
		t.Fatal(err)
	}
	system, err := linkedMatrixSystem()
	if err != nil {
		t.Fatal(err)
	}
	parameters, err := newLinkedVerificationParameters(system)
	if err != nil {
		t.Fatal(err)
	}
	cs, err := frontend.Compile(curve.ScalarField(), r1cs.NewBuilder, &decoderCircuit{})
	if err != nil {
		t.Fatal(err)
	}
	solve := func(s decoderStatement) error {
		a := assignment
		step, err := publicAssignment(s.Step)
		if err != nil {
			t.Fatal(err)
		}
		a.Linked.Step.StatementHash = step.StatementHash
		bundle, linked, err := linkedWitness(s.bytes(), a.Linked.Step, system)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := bundle.checkedPublicWith(parameters, s.bytes(), s.Step); err != nil {
			t.Fatal(err)
		}
		a.Linked = linked
		witness, err := frontend.NewWitness(&a, curve.ScalarField())
		if err != nil {
			t.Fatal(err)
		}
		_, err = cs.Solve(witness)
		return err
	}
	if err := solve(statement); err != nil {
		t.Fatalf("valid joint training witness: %v", err)
	}
	for _, check := range []struct {
		name   string
		offset int
	}{{"initial adapter", 2}, {"projection inputs", 3}} {
		modified := statement
		modified.Step = append([]byte(nil), statement.Step...)
		start := len(statementPrefix) + contextSize + check.offset*fr.Bytes
		slot := modified.Step[start : start+fr.Bytes]
		var value fr.Element
		if err := value.SetBytesCanonical(slot); err != nil {
			t.Fatal(err)
		}
		one := fr.One()
		value.Add(&value, &one)
		encoded := value.Bytes()
		copy(slot, encoded[:])
		if err := solve(modified); err == nil {
			t.Fatalf("accepted mismatched %s digest", check.name)
		}
	}
}
