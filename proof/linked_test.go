package main

import (
	"bytes"
	"testing"

	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"

	"zkfedlora/proof/opening"
)

type bridgeConstraints linkedCircuit

func (c *bridgeConstraints) Define(api frontend.API) error {
	linked := (*linkedCircuit)(c)
	var relations [4]tensor
	if packedBridgeTrace {
		relations = linked.raw(api, tensor{c.Step.Base[:], inputWidth, outputWidth}, tensor{}, tensor{},
			tensor{c.Step.X[:], batch, inputWidth}, tensor{c.Step.G[:], batch, outputWidth})
	}
	return linked.bindTrace(api, relations)
}

func bridgeFixture() projectionCircuit {
	step := projectionCircuit{StatementHash: [2]frontend.Variable{0, 0}}
	arrays := [][]frontend.Variable{
		step.Context[:], step.Salt[:], step.Base[:], step.Y[:], step.GradA[:],
		step.GradB[:], step.GradX[:], step.FinalA[:], step.FinalB[:],
	}
	for _, array := range arrays {
		for i := range array {
			array[i] = 0
		}
	}
	for i := range step.X {
		step.X[i] = i + 1
	}
	for i := range step.G {
		step.G[i] = i - 2
	}
	initial := demoInitialAdapter()
	for i, value := range initial.A {
		step.A[i] = value
	}
	for i, value := range initial.B {
		step.B[i] = value
	}
	return step
}

func TestLinkBindsGroupAndCircuit(t *testing.T) {
	system, err := linkedMatrixSystem()
	if err != nil {
		t.Fatal(err)
	}
	parameters, err := newLinkedVerificationParameters(system)
	if err != nil {
		t.Fatal(err)
	}
	public := []byte("fixed bridge context")
	bundle, assignment, err := linkedWitness(public, bridgeFixture(), system)
	if err != nil {
		t.Fatal(err)
	}
	context := opening.MatrixStatement{Context: matrixStepContext(public), TensorCommitments: bundle.Commitments[:]}
	rho, e, err := bundle.challenges(public)
	if err != nil || !bundle.verifyLink(parameters, rho, e) || !system.Verify(context, bundle.MatrixProof) {
		t.Fatalf("graph proof or group binding failed: %v", err)
	}
	cs, err := frontend.Compile(curve.ScalarField(), r1cs.NewBuilder, &bridgeConstraints{}, frontend.IgnoreUnconstrainedInputs())
	if err != nil {
		t.Fatal(err)
	}
	solve := func(a linkedCircuit) error {
		input := bridgeConstraints(a)
		witness, err := frontend.NewWitness(&input, curve.ScalarField())
		if err != nil {
			return err
		}
		_, err = cs.Solve(witness)
		return err
	}
	if err := solve(assignment); err != nil {
		t.Fatal(err)
	}

	// Give the adversary all graph openings and let it create a fresh valid
	// group response after committing to a different private circuit trace.
	different := assignment
	rebound := bundle
	var value fr.Element
	if _, err := value.SetInterface(different.RawGradA[0]); err != nil {
		t.Fatal(err)
	}
	one := fr.One()
	value.Add(&value, &one)
	different.RawGradA[0] = value
	rebound.TraceDigest, err = nativeTraceDigest(&different, different.TraceSalt.(fr.Element))
	if err != nil {
		t.Fatal(err)
	}
	inputs, err := matrixInputs(assignment.Step)
	if err != nil {
		t.Fatal(err)
	}
	secondStatement, secondProof, openings, err := system.ProveWithOpenings(matrixStepContext(public), inputs)
	if err != nil {
		t.Fatal(err)
	}
	copy(rebound.Commitments[:], secondStatement.TensorCommitments)
	rebound.MatrixProof = secondProof
	mask, err := nativeValues(assignment.Mask[:])
	if err != nil {
		t.Fatal(err)
	}
	var maskBlind fr.Element
	rebound.MaskCommitment, maskBlind, err = parameters.mask.CommitVector(mask)
	if err != nil {
		t.Fatal(err)
	}
	reRho, reE, err := rebound.challenges(public)
	if err != nil || reRho.Equal(&rho) {
		t.Fatalf("trace digest did not change the batching challenge: %v", err)
	}

	indices, err := bridgeIndices(system.TensorNames())
	if err != nil {
		t.Fatal(err)
	}
	rebound.respond(openings, indices, reRho, reE, mask, maskBlind)
	if !rebound.verifyLink(parameters, reRho, reE) || !system.Verify(secondStatement, secondProof) {
		t.Fatal("adversarial fixture must have a valid matrix proof and group response")
	}
	different.Rho, different.Challenge, different.TraceDigest = reRho, reE, rebound.TraceDigest
	for i, value := range rebound.Response {
		different.Response[i] = value
	}
	if err := solve(different); err == nil {
		t.Fatal("accepted an unrelated field trace alongside a linked proof")
	}
	other, _, err := linkedWitness(public, bridgeFixture(), system)
	if err != nil {
		t.Fatal(err)
	}
	if bytes.Equal(bundle.MatrixProof, other.MatrixProof) || bundle.MaskCommitment.Equal(&other.MaskCommitment) {
		t.Fatal("fresh link reused proof randomness")
	}
	bundle.Commitments = other.Commitments
	otherRho, otherE, err := bundle.challenges(public)
	if err != nil || bundle.verifyLink(parameters, otherRho, otherE) {
		t.Fatalf("accepted group response after replacing tensor commitments: %v", err)
	}
}

func TestFactorPaddingBeyondBatch(t *testing.T) {
	if openingRows < rank || openingRows >= 2*rank || openingRows&(openingRows-1) != 0 {
		t.Fatal("opening rows must be the smallest power of two covering the rank")
	}
	if bridgeVectorSize < openingRows*bridgeWidth || bridgeVectorSize < batch*bridgeWidth {
		t.Fatal("bridge truncates a tensor")
	}
	src := make([]int, rank*bridgeWidth)
	for i := range src {
		src[i] = i + 1
	}
	for _, transpose := range []bool{false, true} {
		padded := paddedFactor(src, transpose, 0)
		if len(padded) != openingRows*bridgeWidth {
			t.Fatal("incorrect padded shape")
		}
		for i, value := range padded {
			want := 0
			if transpose {
				if i%openingRows < rank {
					want = src[i/openingRows*rank+i%openingRows]
				}
			} else if i < len(src) {
				want = src[i]
			}
			if value != want {
				t.Fatalf("transpose %t offset %d: got %d want %d", transpose, i, value, want)
			}
		}
	}
}
