package main

import (
	"bytes"
	"fmt"
	"math/big"
	"slices"

	"github.com/consensys/gnark-crypto/ecc"
	"github.com/consensys/gnark-crypto/ecc/bn254"
	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/frontend"

	"zkfedlora/proof/opening"
)

type linkedBundle struct {
	Commitments                  [linkedCommitmentCount]bn254.G1Affine
	TraceDigest, MaskDigest      fr.Element
	MaskCommitment               bn254.G1Affine
	Response                     [bridgeVectorSize]fr.Element
	BlindResponse                fr.Element
	MatrixProof, ArithmeticProof []byte
}

func matrixStepContext(statement []byte) [32]byte {
	return hashNative("linked-matrix-statement", statement)
}

func bridgeIndices(names []string) ([len(linkedTensorNames)]int, error) {
	var result [len(linkedTensorNames)]int
	if len(names) != linkedCommitmentCount {
		return result, fmt.Errorf("unexpected linked graph topology")
	}
	for i, name := range linkedTensorNames {
		index := slices.Index(names, name)
		if index < 0 {
			return result, fmt.Errorf("missing linked tensor %s", name)
		}
		result[i] = index
	}
	return result, nil
}

func nativeValues(values []frontend.Variable) ([]fr.Element, error) {
	out := make([]fr.Element, len(values))
	for i, value := range values {
		if _, err := out[i].SetInterface(value); err != nil {
			return nil, err
		}
	}
	return out, nil
}

func matrixInputs(step projectionCircuit) (opening.ProjectionInputs, error) {
	input := opening.ProjectionInputs{}
	layouts := []struct {
		source      []frontend.Variable
		destination *[]fr.Element
	}{{step.X[:], &input.X}, {step.G[:], &input.G}, {step.A[:], &input.A}, {step.B[:], &input.B}}
	for _, layout := range layouts {
		values, err := nativeValues(layout.source)
		if err != nil {
			return input, err
		}
		*layout.destination = values
	}
	input.X = padRows(input.X, batch, inputWidth, fr.Element{})
	input.B = append(input.B, make([]fr.Element, (bridgeWidth-inputWidth)*rank)...)
	if padMatrixInputs {
		input.A = paddedFactor(input.A, false, fr.Element{})
		input.B = paddedFactor(input.B, true, fr.Element{})
	}
	return input, nil
}

func nativeTraceDigest(c *linkedCircuit, salt fr.Element) (fr.Element, error) {
	fields := []fr.Element{fr.NewElement(traceDomain), salt}
	if packedBridgeTrace {
		relations, err := nativeEffectiveTrace(c)
		if err != nil {
			return fr.Element{}, err
		}
		fields = append(fields, fr.NewElement(uint64(len(relations))))
		for _, relation := range relations {
			packed, err := nativePackedTrace(relation)
			if err != nil {
				return fr.Element{}, err
			}
			fields = append(fields, fr.NewElement(uint64(len(relation))))
			fields = append(fields, packed...)
		}
		return nativeBridgeDigest(fields), nil
	}
	trace := c.trace()[firstTraceHashedTensor:]
	fields = append(fields, fr.NewElement(uint64(len(trace))))
	for _, values := range trace {
		converted, err := nativeValues(values)
		if err != nil {
			return fr.Element{}, err
		}
		fields = append(fields, fr.NewElement(uint64(len(values))))
		fields = append(fields, converted...)
	}
	return nativeBridgeDigest(fields), nil
}

func nativeMaskDigest(mask []fr.Element, salt fr.Element) fr.Element {
	fields := []fr.Element{fr.NewElement(maskDomain), salt, fr.NewElement(uint64(len(mask)))}
	return nativeBridgeDigest(append(fields, mask...))
}

func linkChallenge(label string, message []byte) (fr.Element, error) {
	samples, err := fr.Hash(message, []byte("zkfedlora/bn254/linked-training/"+linkedChallengeVersion+"/"+label), 2)
	if err != nil {
		return fr.Element{}, err
	}
	for _, sample := range samples {
		if !sample.IsZero() {
			return sample, nil
		}
	}
	return fr.Element{}, fmt.Errorf("zero linked training challenge")
}

func (b *linkedBundle) challenges(statement []byte) (rho, e fr.Element, err error) {
	canonical := hashNative("step-statement", statement)
	message := append([]byte(nil), canonical[:]...)
	for _, point := range b.Commitments {
		encoded := point.Bytes()
		message = append(message, encoded[:]...)
	}
	trace := b.TraceDigest.Bytes()
	message = append(message, trace[:]...)
	rho, err = linkChallenge("tensor-weights", message)
	if err != nil {
		return rho, e, err
	}
	encodedRho := rho.Bytes()
	maskPoint := b.MaskCommitment.Bytes()
	maskDigest := b.MaskDigest.Bytes()
	message = append(message, encodedRho[:]...)
	message = append(message, maskPoint[:]...)
	message = append(message, maskDigest[:]...)
	e, err = linkChallenge("mask-response", message)
	return rho, e, err
}

func rhoPowers(rho fr.Element) [len(linkedTensorNames)]fr.Element {
	var weights [len(linkedTensorNames)]fr.Element
	weights[0] = fr.One()
	for i := 1; i < len(weights); i++ {
		weights[i].Mul(&weights[i-1], &rho)
	}
	bindPartialSums(weights[:])
	return weights
}

func (b *linkedBundle) public(step projectionCircuit, rho, e fr.Element) linkedCircuit {
	result := linkedCircuit{Step: step, TraceDigest: b.TraceDigest, MaskDigest: b.MaskDigest, Rho: rho, Challenge: e}
	for i, value := range b.Response {
		result.Response[i] = value
	}
	return result
}

func linkedWitness(statement []byte, step projectionCircuit, system *opening.MatrixProofSystem) (linkedBundle, linkedCircuit, error) {
	return linkedWitnessProfiled(statement, step, system, nil)
}

func linkedWitnessProfiled(statement []byte, step projectionCircuit, system *opening.MatrixProofSystem, profile *decoderProfile) (linkedBundle, linkedCircuit, error) {
	var b linkedBundle
	c := linkedCircuit{Step: step}
	indices, err := bridgeIndices(system.TensorNames())
	if err != nil {
		return b, c, err
	}
	inputs, err := matrixInputs(step)
	if err != nil {
		return b, c, err
	}
	matrix, proof, openings, err := system.ProveWithOpenings(matrixStepContext(statement), inputs)
	if err != nil {
		return b, c, err
	}
	profile.lap("matrix_proof_ms")
	copy(b.Commitments[:], matrix.TensorCommitments)
	b.MatrixProof = proof
	c.setRaw(openings, indices)
	var traceSalt, maskSalt fr.Element
	for _, salt := range []*fr.Element{&traceSalt, &maskSalt} {
		if _, err := salt.SetRandom(); err != nil {
			return b, c, err
		}
	}
	c.TraceSalt, c.MaskSalt = traceSalt, maskSalt
	b.TraceDigest, err = nativeTraceDigest(&c, traceSalt)
	if err != nil {
		return b, c, err
	}
	mask := make([]fr.Element, bridgeVectorSize)
	for i := range mask {
		if _, err := mask[i].SetRandom(); err != nil {
			return b, c, err
		}
		c.Mask[i] = mask[i]
	}
	b.MaskDigest = nativeMaskDigest(mask, maskSalt)
	parameters, err := opening.NewHiddenParameters(bridgeVectorSize)
	if err != nil {
		return b, c, err
	}
	var maskBlind fr.Element
	b.MaskCommitment, maskBlind, err = parameters.CommitVector(mask)
	if err != nil {
		return b, c, err
	}
	rho, e, err := b.challenges(statement)
	if err != nil {
		return b, c, err
	}
	b.respond(openings, indices, rho, e, mask, maskBlind)
	for i, value := range b.Response {
		c.Response[i] = value
	}
	c.TraceDigest, c.MaskDigest, c.Rho, c.Challenge = b.TraceDigest, b.MaskDigest, rho, e
	return b, c, nil
}

func (b *linkedBundle) respond(openings []opening.TensorOpening, indices [len(linkedTensorNames)]int,
	rho, e fr.Element, mask []fr.Element, maskBlind fr.Element,
) {
	weights := rhoPowers(rho)
	var mixed [bridgeVectorSize]fr.Element
	var blind, product fr.Element
	for i, index := range indices {
		tensor := openings[index]
		for j, value := range tensor.Values {
			mixed[j].Add(&mixed[j], product.Mul(&weights[i], &value))
		}
		blind.Add(&blind, product.Mul(&weights[i], &tensor.Blind))
	}
	for i := range b.Response {
		b.Response[i].Mul(&e, &mixed[i]).Add(&b.Response[i], &mask[i])
	}
	b.BlindResponse.Mul(&e, &blind).Add(&b.BlindResponse, &maskBlind)
}

// These public parameters are read-only. Each call still constructs its own
// transcript, Fiat–Shamir challenges, and proof verification state.
type linkedVerificationParameters struct {
	matrix *opening.MatrixProofSystem
	mask   opening.HiddenParameters
}

func newLinkedVerificationParameters(matrix *opening.MatrixProofSystem) (linkedVerificationParameters, error) {
	mask, err := opening.NewHiddenParameters(bridgeVectorSize)
	return linkedVerificationParameters{matrix: matrix, mask: mask}, err
}

func (b *linkedBundle) verifyLink(parameters linkedVerificationParameters, rho, e fr.Element) bool {
	claim, err := b.responseCommitment(parameters, rho, e)
	if err != nil {
		return false
	}
	return parameters.mask.VerifyVectorOpening(claim, b.Response[:], b.BlindResponse)
}

func (b *linkedBundle) responseCommitment(parameters linkedVerificationParameters, rho, e fr.Element) (bn254.G1Affine, error) {
	indices, err := bridgeIndices(parameters.matrix.TensorNames())
	if err != nil {
		return bn254.G1Affine{}, err
	}
	weights := rhoPowers(rho)
	points := make([]bn254.G1Affine, len(weights))
	for i, index := range indices {
		points[i] = b.Commitments[index]
	}
	var mixed, claim bn254.G1Affine
	if _, err := mixed.MultiExp(points, weights[:], ecc.MultiExpConfig{NbTasks: 1}); err != nil {
		return bn254.G1Affine{}, err
	}
	claim.ScalarMultiplication(&mixed, e.BigInt(new(big.Int)))
	claim.Add(&claim, &b.MaskCommitment)
	return claim, nil
}

func proveLinked(directory, statementPath, witnessPath, proofPath string) error {
	return proveLinkedWith(statementPath, witnessPath, proofPath, func(assignment frontend.Circuit, profile *decoderProfile) (groth16.Proof, error) {
		return proveGroth16Profiled(directory, assignment, profile)
	})
}

func proveLinkedWith(statementPath, witnessPath, proofPath string, prove proveDecoderArithmetic) error {
	if compactProjection {
		p, err := compactParameters()
		if err != nil {
			return err
		}
		return p.proveCompact(decoderProverRequest{Statement: statementPath, Witness: witnessPath, Bundle: proofPath}, prove)
	}
	statement, err := readStatement(statementPath)
	if err != nil {
		return err
	}
	step, err := privateAssignment(statement, witnessPath)
	if err != nil {
		return err
	}
	system, err := linkedMatrixSystem()
	if err != nil {
		return err
	}
	bundle, assignment, err := linkedWitness(statement, step, system)
	if err != nil {
		return err
	}
	proof, err := prove(&assignment, nil)
	if err != nil {
		return err
	}
	return saveLinkedProof(proofPath, &bundle, proof)
}

func saveLinkedProof(proofPath string, bundle *linkedBundle, proof groth16.Proof) error {
	var encoded bytes.Buffer
	if _, err := proof.WriteTo(&encoded); err != nil {
		return err
	}
	bundle.ArithmeticProof = encoded.Bytes()
	return save(proofPath, bytes.NewReader(bundle.encode()))
}

func verifyLinked(keyPath, statementPath, bundlePath string) error {
	statement, err := readStatement(statementPath)
	if err != nil {
		return err
	}
	raw, err := readLimited(bundlePath, int64(maxLinkedBytes))
	if err != nil {
		return err
	}
	if compactProjection {
		return verifyCompactFile(keyPath, statement, raw)
	}
	b, err := decodeLinked(raw)
	if err != nil {
		return err
	}
	public, err := b.checkedPublic(statement, statement)
	if err != nil {
		return err
	}
	if err := verifyGroth16(keyPath, &public, b.ArithmeticProof); err != nil {
		return fmt.Errorf("invalid linked Q16 proof: %w", err)
	}
	digest := hashNative("step-statement", statement)
	fmt.Printf("ACCEPT LINKED %x (matrix=%d bytes, arithmetic=%d bytes, bundle=%d bytes)\n",
		digest, len(b.MatrixProof), len(b.ArithmeticProof), len(raw))
	return nil
}

func (b *linkedBundle) checkedPublic(statement, step []byte) (linkedCircuit, error) {
	parameters, err := projectionVerificationParameters()
	if err != nil {
		return linkedCircuit{}, err
	}
	return b.checkedPublicWith(parameters, statement, step)
}

func projectionVerificationParameters() (linkedVerificationParameters, error) {
	if compactProjection {
		return compactParameters()
	}
	system, err := linkedMatrixSystem()
	if err != nil {
		return linkedVerificationParameters{}, err
	}
	return newLinkedVerificationParameters(system)
}

func checkProjectionBundle(vk groth16.VerifyingKey, statement, raw []byte,
	loadParameters func() (linkedVerificationParameters, error),
) error {
	if compactProjection {
		p, err := loadParameters()
		if err != nil {
			return err
		}
		return checkCompactProjection(vk, statement, raw, p)
	}
	bundle, err := decodeLinked(raw)
	if err != nil {
		return err
	}
	parameters, err := loadParameters()
	if err != nil {
		return err
	}
	public, err := bundle.checkedPublicWith(parameters, statement, statement)
	if err != nil {
		return err
	}
	return verifyGroth16WithKey(vk, &public, bundle.ArithmeticProof)
}

func (b *linkedBundle) checkedPublicWith(parameters linkedVerificationParameters, statement, step []byte) (linkedCircuit, error) {
	rho, e, err := b.challenges(statement)
	if err != nil {
		return linkedCircuit{}, err
	}
	if !b.verifyLink(parameters, rho, e) {
		return linkedCircuit{}, fmt.Errorf("invalid linked tensor opening")
	}
	matrix := opening.MatrixStatement{Context: matrixStepContext(statement), TensorCommitments: b.Commitments[:]}
	if !parameters.matrix.Verify(matrix, b.MatrixProof) {
		return linkedCircuit{}, fmt.Errorf("invalid LoRA matrix proof")
	}
	assignment, err := publicAssignment(step)
	if err != nil {
		return linkedCircuit{}, err
	}
	return b.public(assignment, rho, e), nil
}
