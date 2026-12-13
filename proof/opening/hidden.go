package opening

import (
	"bytes"
	"fmt"
	"math/bits"
	"time"

	"github.com/consensys/gnark-crypto/ecc/bn254"
	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
)

const (
	maxHiddenElements = 4096
	maxHiddenClaims   = 64
	hiddenMagic       = "ZHO1"
)

type HiddenParameters struct {
	basis                basis
	vectorBlindGenerator point
	valueBlindGenerator  point
}

// HiddenClaim supplies an ordered, public MLE point and a Pedersen commitment to its evaluation.
type HiddenClaim struct {
	At         []fr.Element
	Commitment bn254.G1Affine
}

type HiddenStatement struct {
	Context [32]byte
	Tensor  bn254.G1Affine
	Claims  []HiddenClaim
}

type HiddenWitness struct {
	Values           []fr.Element
	TensorBlind      fr.Element
	EvaluationBlinds []fr.Element
}

func NewHiddenParameters(size int) (HiddenParameters, error) {
	if size <= 0 || size > maxHiddenElements || size&(size-1) != 0 {
		return HiddenParameters{}, fmt.Errorf("tensor size must be a power of two in [1,%d]", maxHiddenElements)
	}
	base, err := newBasis(size)
	if err != nil {
		return HiddenParameters{}, err
	}
	dst := []byte("zkfedlora-hidden-open-bn254g1-v1")
	vectorBlind, err := bn254.HashToG1([]byte("tensor-blinding"), dst)
	if err != nil {
		return HiddenParameters{}, err
	}
	valueBlind, err := bn254.HashToG1([]byte("evaluation-blinding"), dst)
	if err != nil {
		return HiddenParameters{}, err
	}
	return HiddenParameters{base, vectorBlind, valueBlind}, nil
}

func (p HiddenParameters) vectorCommit(values []scalar, blind scalar) point {
	return addPoint(msm(p.basis.g, values), scalePoint(p.vectorBlindGenerator, blind))
}

func (p HiddenParameters) valueCommit(value, blind scalar) point {
	return addPoint(scalePoint(p.basis.q, value), scalePoint(p.valueBlindGenerator, blind))
}

func (p HiddenParameters) CommitVector(values []fr.Element) (bn254.G1Affine, fr.Element, error) {
	if len(p.basis.g) == 0 || len(values) != len(p.basis.g) {
		return point{}, scalar{}, fmt.Errorf("invalid tensor length")
	}
	var blind scalar
	if _, err := blind.SetRandom(); err != nil {
		return point{}, scalar{}, err
	}
	return p.vectorCommit(values, blind), blind, nil
}

// VerifyVectorOpening checks a supplied vector and blind under this basis.
func (p HiddenParameters) VerifyVectorOpening(commitment bn254.G1Affine, values []fr.Element, blind fr.Element) bool {
	if len(p.basis.g) == 0 || len(values) != len(p.basis.g) || !validPoint(commitment) {
		return false
	}
	expected := p.vectorCommit(values, blind)
	return expected.Equal(&commitment)
}

func (p HiddenParameters) CommitEvaluation(value fr.Element) (bn254.G1Affine, fr.Element, error) {
	if len(p.basis.g) == 0 {
		return point{}, scalar{}, fmt.Errorf("missing hidden opening parameters")
	}
	var blind scalar
	if _, err := blind.SetRandom(); err != nil {
		return point{}, scalar{}, err
	}
	return p.valueCommit(value, blind), blind, nil
}

type hiddenReduction struct {
	t               transcript
	b               []scalar
	rho             scalar
	valueCommitment point
}

func (p HiddenParameters) reduce(statement HiddenStatement, profile *OpeningProfile) (hiddenReduction, error) {
	var start time.Time
	if profile != nil {
		start = time.Now()
	}
	size := len(p.basis.g)
	queryCount := len(statement.Claims)
	if size == 0 || queryCount == 0 || queryCount > maxHiddenClaims || !validPoint(statement.Tensor) {
		return hiddenReduction{}, fmt.Errorf("invalid hidden opening statement")
	}
	t := newTranscript("hidden-mle-opening-v1")
	t.absorb("context", statement.Context[:])
	t.integer("length", size)
	t.group("tensor", statement.Tensor)
	t.integer("claims", queryCount)
	for _, query := range statement.Claims {
		if len(query.At) != bits.Len(uint(size))-1 || !validPoint(query.Commitment) {
			return hiddenReduction{}, fmt.Errorf("invalid evaluation claim")
		}
		for _, coordinate := range query.At {
			t.field("point", coordinate)
		}
		t.group("value-commitment", query.Commitment)
	}
	rho := t.challenge("batch")
	if profile != nil {
		lap(&start, &profile.Statement)
	}
	b := make([]scalar, size)
	commitments := make([]point, queryCount)
	coefficients := make([]scalar, queryCount)
	coefficient := fr.One()
	var product scalar
	for i, query := range statement.Claims {
		commitments[i], coefficients[i] = query.Commitment, coefficient
		for j, weight := range weights(query.At) {
			b[j].Add(&b[j], product.Mul(&coefficient, &weight))
		}
		coefficient.Mul(&coefficient, &rho)
	}
	if profile != nil {
		lap(&start, &profile.MLE)
	}
	valueCommitment := msm(commitments, coefficients)
	if profile != nil {
		lap(&start, &profile.EvaluationMSM)
	}
	return hiddenReduction{t, b, rho, valueCommitment}, nil
}

type hiddenProof struct {
	vectorMask, evaluationMask               point
	tensorResponse, evalResponse, evaluation scalar
	inner                                    ipaProof
}

func (p hiddenProof) challenge(t *transcript) scalar {
	t.group("tensor-mask", p.vectorMask)
	t.group("evaluation-mask", p.evaluationMask)
	return t.challenge("mask")
}

func (p hiddenProof) innerContext(t transcript, vector point) transcript {
	t.field("tensor-blind-response", p.tensorResponse)
	t.field("evaluation-blind-response", p.evalResponse)
	t.field("evaluation-response", p.evaluation)
	t.group("masked-unblinded-tensor", vector)
	return t
}

// Prove returns a masked proof for the shared tensor and committed evaluations.
// The unmasked evaluations, tensor entries and blindings are witness data.
func (p HiddenParameters) Prove(statement HiddenStatement, witness HiddenWitness) ([]byte, error) {
	return p.prove(statement, witness, nil)
}

func (p HiddenParameters) prove(statement HiddenStatement, witness HiddenWitness, profile *OpeningProfile) ([]byte, error) {
	reduction, err := p.reduce(statement, profile)
	if err != nil {
		return nil, err
	}
	var start time.Time
	if profile != nil {
		start = time.Now()
	}
	if len(witness.Values) != len(reduction.b) || len(witness.EvaluationBlinds) != len(statement.Claims) {
		return nil, fmt.Errorf("witness shape does not match hidden opening statement")
	}
	actual := p.vectorCommit(witness.Values, witness.TensorBlind)
	if !actual.Equal(&statement.Tensor) {
		return nil, fmt.Errorf("tensor commitment does not match witness")
	}
	var combinedBlind, product scalar
	coefficient := fr.One()
	for i, query := range statement.Claims {
		blind := witness.EvaluationBlinds[i]
		expected := p.valueCommit(inner(witness.Values, weights(query.At)), blind)
		if !expected.Equal(&query.Commitment) {
			return nil, fmt.Errorf("evaluation commitment %d does not match witness", i)
		}
		combinedBlind.Add(&combinedBlind, product.Mul(&blind, &coefficient))
		coefficient.Mul(&coefficient, &reduction.rho)
	}
	if profile != nil {
		lap(&start, &profile.WitnessChecks)
	}
	return p.proveReduced(reduction, witness.Values, witness.TensorBlind, combinedBlind, profile)
}

func (p HiddenParameters) proveReduced(reduction hiddenReduction, values []scalar, blind, combinedBlind scalar, profile *OpeningProfile) ([]byte, error) {
	var start time.Time
	if profile != nil {
		start = time.Now()
	}
	mask := make([]scalar, len(reduction.b))
	for i := range mask {
		if _, err := mask[i].SetRandom(); err != nil {
			return nil, err
		}
	}
	var tensorMaskBlind, evalMaskBlind scalar
	for _, value := range []*scalar{&tensorMaskBlind, &evalMaskBlind} {
		if _, err := value.SetRandom(); err != nil {
			return nil, err
		}
	}
	proof := hiddenProof{
		vectorMask:     p.vectorCommit(mask, tensorMaskBlind),
		evaluationMask: p.valueCommit(inner(mask, reduction.b), evalMaskBlind),
	}
	e := proof.challenge(&reduction.t)
	response := make([]scalar, len(mask))
	for i := range response {
		response[i].Mul(&e, &values[i]).Add(&response[i], &mask[i])
	}
	proof.tensorResponse.Mul(&e, &blind).Add(&proof.tensorResponse, &tensorMaskBlind)
	proof.evalResponse.Mul(&e, &combinedBlind).Add(&proof.evalResponse, &evalMaskBlind)
	proof.evaluation = inner(response, reduction.b)
	vector := msm(p.basis.g, response)
	context := proof.innerContext(reduction.t, vector)
	if profile != nil {
		lap(&start, &profile.MaskAndResponse)
	}
	proof.inner = p.basis.proveLinear(context, response, reduction.b, profile)
	if profile != nil {
		start = time.Now()
	}
	encoded := proof.encode()
	if profile != nil {
		lap(&start, &profile.Encoding)
	}
	return encoded, nil
}

// Verify takes public commitments and encoded proof bytes. Its size and claim
// limits are derived from the expected tensor, rather than from the proof.
func (p HiddenParameters) Verify(statement HiddenStatement, encoded []byte) bool {
	if len(p.basis.g) == 0 {
		return false
	}
	proof, ok := decodeHidden(encoded, bits.Len(uint(len(p.basis.g)))-1)
	if !ok {
		return false
	}
	reduction, err := p.reduce(statement, nil)
	if err != nil {
		return false
	}
	return p.verifyReduced(reduction, statement.Tensor, proof)
}

func (p HiddenParameters) verifyReduced(reduction hiddenReduction, tensor point, proof hiddenProof) bool {
	e := proof.challenge(&reduction.t)
	evaluation := addPoint(proof.evaluationMask, scalePoint(reduction.valueCommitment, e))
	expected := p.valueCommit(proof.evaluation, proof.evalResponse)
	if !evaluation.Equal(&expected) {
		return false
	}
	blinded := addPoint(proof.vectorMask, scalePoint(tensor, e))
	var vector point
	subtraction := scalePoint(p.vectorBlindGenerator, proof.tensorResponse)
	vector.Sub(&blinded, &subtraction)
	return p.basis.verifyLinear(proof.innerContext(reduction.t, vector), vector, reduction.b, proof.evaluation, proof.inner)
}

func (p hiddenProof) encode() []byte {
	result := []byte(hiddenMagic)
	for _, value := range []point{p.vectorMask, p.evaluationMask} {
		encoded := value.Bytes()
		result = append(result, encoded[:]...)
	}
	for _, value := range []scalar{p.tensorResponse, p.evalResponse, p.evaluation} {
		encoded := value.Bytes()
		result = append(result, encoded[:]...)
	}
	for _, round := range p.inner.rounds {
		l, r := round.l.Bytes(), round.r.Bytes()
		result = append(result, l[:]...)
		result = append(result, r[:]...)
	}
	final := p.inner.final.Bytes()
	return append(result, final[:]...)
}

func hiddenProofSize(rounds int) int {
	const pointSize = bn254.SizeOfG1AffineCompressed
	return len(hiddenMagic) + (2+2*rounds)*pointSize + 4*fr.Bytes
}

func decodeHidden(encoded []byte, rounds int) (hiddenProof, bool) {
	const pointSize = bn254.SizeOfG1AffineCompressed
	if len(encoded) != hiddenProofSize(rounds) || !bytes.HasPrefix(encoded, []byte(hiddenMagic)) {
		return hiddenProof{}, false
	}
	remaining := encoded[len(hiddenMagic):]
	readPoint := func(destination *point) bool {
		read, err := destination.SetBytes(remaining[:pointSize])
		remaining = remaining[pointSize:]
		return err == nil && read == pointSize
	}
	readScalar := func(destination *scalar) bool {
		err := destination.SetBytesCanonical(remaining[:fr.Bytes])
		remaining = remaining[fr.Bytes:]
		return err == nil
	}
	proof := hiddenProof{}
	if !readPoint(&proof.vectorMask) || !readPoint(&proof.evaluationMask) {
		return hiddenProof{}, false
	}
	if !readScalar(&proof.tensorResponse) || !readScalar(&proof.evalResponse) || !readScalar(&proof.evaluation) {
		return hiddenProof{}, false
	}
	proof.inner.rounds = make([]ipaRound, rounds)
	for i := range proof.inner.rounds {
		round := &proof.inner.rounds[i]
		if !readPoint(&round.l) || !readPoint(&round.r) {
			return hiddenProof{}, false
		}
	}
	if !readScalar(&proof.inner.final) {
		return hiddenProof{}, false
	}
	return proof, true
}
