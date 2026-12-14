package opening

import (
	"fmt"
	"math/bits"

	"github.com/consensys/gnark-crypto/ecc/bn254"
	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
)

// MatrixConfig fixes the finite-field LoRA projection topology and opening policy.
type MatrixConfig struct {
	Tokens, Width, Rank  int
	Dense, BatchOpenings bool
}

// MatrixConfigForVariant selects one of the measured graph and opening combinations.
func MatrixConfigForVariant(tokens, width, rank int, variant string) (MatrixConfig, error) {
	config := MatrixConfig{Tokens: tokens, Width: width, Rank: rank}
	switch variant {
	case "dense-per-point":
		config.Dense = true
	case "low-rank-per-point":
	case "low-rank-batched":
		config.BatchOpenings = true
	default:
		return MatrixConfig{}, fmt.Errorf("unknown private matrix variant %q", variant)
	}
	return config, nil
}

// ProjectionInputs uses row-major tensors X and G of shape Tokens x Width,
// A of shape Rank x Width, and B of shape Width x Rank.
type ProjectionInputs struct {
	X, G, A, B []fr.Element
}

// MatrixStatement carries commitments in TensorNames order.
type MatrixStatement struct {
	Context           [32]byte
	TensorCommitments []bn254.G1Affine
}

// MatrixProofSystem combines committed Sumcheck and masked MLE openings for a fixed graph.
type MatrixProofSystem struct {
	g          graph
	parameters HiddenParameters
	batched    bool
	folded     bool
	layout     *RankLayout
}

// Wide low-rank graphs never create a width-squared tensor. Keep dense
// benchmarks and the common hidden vector bound unchanged.
func checkProjection(n, d, r int, dense bool) error {
	if dense || d <= 64 {
		return checkBenchmark(n, d, r, 1)
	}
	if d > 512 || d&(d-1) != 0 || n < 1 || r < 1 || n > maxHiddenElements/d || r > maxHiddenElements/d {
		return fmt.Errorf("unsupported wide projection or hidden vector too long")
	}
	return checkBenchmark(n, 64, r, 1)
}

func NewMatrixProofSystem(config MatrixConfig) (*MatrixProofSystem, error) {
	if err := checkProjection(config.Tokens, config.Width, config.Rank, config.Dense); err != nil {
		return nil, err
	}
	g := projectionGraph(config.Tokens, config.Width, config.Rank, !config.Dense)
	maxSize := 0
	for _, shape := range g.shapes {
		maxSize = max(maxSize, shape.rows*shape.cols)
	}
	p, err := NewHiddenParameters(maxSize)
	if err != nil {
		return nil, err
	}
	return &MatrixProofSystem{g: g, parameters: p, batched: config.BatchOpenings}, nil
}

func (p *MatrixProofSystem) TensorNames() []string {
	return append([]string(nil), p.g.order...)
}

func (p *MatrixProofSystem) tensorParameters(name string) HiddenParameters {
	parameters := p.parameters
	shape := p.g.shapes[name]
	parameters.basis.g = parameters.basis.g[:shape.rows*shape.cols]
	return parameters
}

func (p *MatrixProofSystem) witness(source ProjectionInputs) (map[string]matrix, error) {
	values := map[string][]scalar{"X": source.X, "G": source.G, "A": source.A, "B": source.B}
	if p.layout != nil {
		if err := p.layout.inputs(values); err != nil {
			return nil, err
		}
	} else if _, split := p.g.shapes["ATail"]; split {
		if err := p.splitInputs(values); err != nil {
			return nil, err
		}
	}
	inputs := make(map[string]matrix, len(values))
	for name := range values {
		shape := p.g.shapes[name]
		if len(values[name]) != shape.rows*shape.cols {
			return nil, fmt.Errorf("incompatible input shape: %s", name)
		}
		inputs[name] = matrix{shape.rows, shape.cols, append([]scalar(nil), values[name]...)}
	}
	return p.g.fillWitness(inputs), nil
}

func (p *MatrixProofSystem) commit(context [32]byte, witness map[string]matrix) (MatrixStatement, []scalar, error) {
	statement := MatrixStatement{Context: context, TensorCommitments: make([]point, len(p.g.order))}
	blinds := make([]scalar, len(p.g.order))
	for i, name := range p.g.order {
		commitment, blind, err := p.tensorParameters(name).CommitVector(witness[name].data)
		if err != nil {
			return MatrixStatement{}, nil, err
		}
		statement.TensorCommitments[i], blinds[i] = commitment, blind
	}
	return statement, blinds, nil
}

func (p *MatrixProofSystem) transcript(statement MatrixStatement) (transcript, bool) {
	t := newTranscript("private-projection-v1")
	if p.folded {
		t.absorb("opening-policy", []byte("fold-v1"))
	}
	if len(statement.TensorCommitments) != len(p.g.order) {
		return t, false
	}
	t.absorb("application-context", statement.Context[:])
	t.absorb("graph", []byte(p.g.name))
	if p.batched {
		t.absorb("openings", []byte("batched"))
	} else {
		t.absorb("openings", []byte("per-point"))
	}
	for i, name := range p.g.order {
		commitment := statement.TensorCommitments[i]
		if !validPoint(commitment) {
			return t, false
		}
		shape := p.g.shapes[name]
		t.absorb("tensor", []byte(name))
		t.integer("rows", shape.rows)
		t.integer("columns", shape.cols)
		t.group("commitment", commitment)
	}
	return t, true
}

type relationQueries struct {
	points      [3][]scalar
	evaluations [3]committedScalar
}

type pendingOpening struct {
	claim HiddenClaim
	blind scalar
}

func (p *MatrixProofSystem) accumulate(index int, queries relationQueries, pending map[string][]pendingOpening) {
	relation := p.g.relations[index]
	for i, name := range [3]string{relation.out, relation.left.name, relation.right.name} {
		evaluation := queries.evaluations[i]
		entry := pendingOpening{HiddenClaim{queries.points[i], evaluation.commitment}, evaluation.blind}
		pending[name] = append(pending[name], entry)
	}
}

func (p *MatrixProofSystem) proveRelation(t transcript, index int, witness map[string]matrix) (privateRelation, relationQueries, error) {
	g := p.g
	relation := g.relations[index]
	a, b, out := relation.left.matrix(witness), relation.right.matrix(witness), witness[relation.out]
	t, u, v := relationContext(t, index, out.rows, out.cols)
	outputAt := (ref{}).coordinates(u, v)
	output, err := p.parameters.commitScalar(inner(out.data, weights(outputAt)))
	if err != nil {
		return privateRelation{}, relationQueries{}, err
	}
	t.group("output-evaluation", output.commitment)
	proof := privateRelation{output: output.commitment}
	current := output
	left, right := dotRestrictions(a, b, u, v)
	foldedAt := make([]scalar, 0, bits.Len(uint(len(left)))-1)
	for len(left) > 1 {
		poly := roundPolynomial(left, right)
		message, next, x, err := p.parameters.proveRound(&t, current, poly)
		if err != nil {
			return privateRelation{}, relationQueries{}, err
		}
		current = next
		proof.rounds = append(proof.rounds, message)
		foldedAt = append(foldedAt, x)
		left, right = foldAdjacent(left, x), foldAdjacent(right, x)
	}
	leftValue, err := p.parameters.commitScalar(left[0])
	if err != nil {
		return privateRelation{}, relationQueries{}, err
	}
	rightValue, err := p.parameters.commitScalar(right[0])
	if err != nil {
		return privateRelation{}, relationQueries{}, err
	}
	proof.left, proof.right = leftValue.commitment, rightValue.commitment
	proof.product, err = p.parameters.proveProduct(&t, leftValue, rightValue, current)
	queries := relationQueries{
		points:      [3][]scalar{outputAt, relation.left.coordinates(u, foldedAt), relation.right.coordinates(foldedAt, v)},
		evaluations: [3]committedScalar{output, leftValue, rightValue},
	}
	return proof, queries, err
}

func (p *MatrixProofSystem) verifyRelation(t transcript, index int, proof privateRelation) (relationQueries, bool) {
	relation := p.g.relations[index]
	output := p.g.shapes[relation.out]
	t, u, v := relationContext(t, index, output.rows, output.cols)
	t.group("output-evaluation", proof.output)
	current := proof.output
	foldedAt := make([]scalar, 0, len(proof.rounds))
	for _, message := range proof.rounds {
		next, x, ok := p.parameters.verifyRound(&t, current, message)
		if !ok {
			return relationQueries{}, false
		}
		current = next
		foldedAt = append(foldedAt, x)
	}
	if !p.parameters.verifyProduct(&t, proof.left, proof.right, current, proof.product) {
		return relationQueries{}, false
	}
	return relationQueries{
		points:      [3][]scalar{(ref{}).coordinates(u, v), relation.left.coordinates(u, foldedAt), relation.right.coordinates(foldedAt, v)},
		evaluations: [3]committedScalar{{commitment: proof.output}, {commitment: proof.left}, {commitment: proof.right}},
	}, true
}

func (p *MatrixProofSystem) openingStep(length int) int {
	if p.batched {
		return length
	}
	return 1
}

func openingStatement(t transcript, name string, tensor point, queries []pendingOpening) HiddenStatement {
	t.absorb("tensor-opening", []byte(name))
	statement := HiddenStatement{Context: t, Tensor: tensor, Claims: make([]HiddenClaim, len(queries))}
	for i, query := range queries {
		statement.Claims[i] = query.claim
	}
	return statement
}

func (p *MatrixProofSystem) prove(statement MatrixStatement, witness map[string]matrix, blinds []scalar) ([]byte, error) {
	return p.provePhases(statement, witness, blinds, nil, nil)
}

func (p *MatrixProofSystem) provePhases(statement MatrixStatement, witness map[string]matrix, blinds []scalar, beforeOpenings func(), profile *OpeningProfile) ([]byte, error) {
	t, ok := p.transcript(statement)
	if !ok {
		return nil, fmt.Errorf("invalid matrix statement")
	}
	pending := make(map[string][]pendingOpening, len(p.g.order))
	var frame []byte
	if p.joint() {
		var err error
		frame, err = p.proveJoint(t, witness, pending)
		if err != nil {
			return nil, err
		}
	} else {
		frame = []byte(privateMagic)
		for i, relation := range p.g.relations {
			proof, queries, err := p.proveRelation(t, i, witness)
			if err != nil {
				return nil, fmt.Errorf("%s: %w", relation.out, err)
			}
			p.accumulate(i, queries, pending)
			frame = appendRelation(frame, proof)
		}
	}
	t.absorb("committed-sumcheck", frame)
	if beforeOpenings != nil {
		beforeOpenings()
	}
	if p.folded {
		tail, err := p.foldOpenings(t, statement, pending, witness, blinds, nil, profile)
		return append(frame, tail...), err
	}
	for i, name := range p.g.order {
		queries := pending[name]
		step := p.openingStep(len(queries))
		for start := 0; start < len(queries); start += step {
			group := queries[start : start+step]
			opening := openingStatement(t, name, statement.TensorCommitments[i], group)
			openingWitness := HiddenWitness{
				Values:           witness[name].data,
				TensorBlind:      blinds[i],
				EvaluationBlinds: make([]scalar, len(group)),
			}
			for j, query := range group {
				openingWitness.EvaluationBlinds[j] = query.blind
			}
			proof, err := p.tensorParameters(name).prove(opening, openingWitness, profile)
			if err != nil {
				return nil, fmt.Errorf("%s opening: %w", name, err)
			}
			frame = append(frame, proof...)
		}
	}
	return frame, nil
}

func (p *MatrixProofSystem) Prove(context [32]byte, inputs ProjectionInputs) (MatrixStatement, []byte, error) {
	statement, proof, _, err := p.ProveWithOpenings(context, inputs)
	return statement, proof, err
}

// TensorOpening is private prover data in TensorNames order.
type TensorOpening struct {
	Values []fr.Element
	Blind  fr.Element
}

// ProveWithOpenings also returns witness openings for a linked arithmetic proof.
func (p *MatrixProofSystem) ProveWithOpenings(context [32]byte, inputs ProjectionInputs) (MatrixStatement, []byte, []TensorOpening, error) {
	witness, err := p.witness(inputs)
	if err != nil {
		return MatrixStatement{}, nil, nil, err
	}
	statement, blinds, err := p.commit(context, witness)
	if err != nil {
		return MatrixStatement{}, nil, nil, err
	}
	proof, err := p.prove(statement, witness, blinds)
	if err != nil {
		return MatrixStatement{}, nil, nil, err
	}
	openings := make([]TensorOpening, len(p.g.order))
	for i, name := range p.g.order {
		openings[i] = TensorOpening{Values: witness[name].data, Blind: blinds[i]}
	}
	return statement, proof, openings, nil
}

func (p *MatrixProofSystem) Verify(statement MatrixStatement, encoded []byte) bool {
	return p.verifyPhases(statement, encoded, nil)
}

func (p *MatrixProofSystem) verifyPhases(statement MatrixStatement, encoded []byte, beforeOpenings func()) bool {
	t, ok := p.transcript(statement)
	if !ok || len(encoded) < len(privateMagic) || string(encoded[:len(privateMagic)]) != privateMagic {
		return false
	}
	wire := relationReader{encoded: encoded, offset: len(privateMagic)}
	pending := make(map[string][]pendingOpening, len(p.g.order))
	if p.joint() {
		if !p.verifyJoint(t, &wire, pending) {
			return false
		}
	} else {
		for i, relation := range p.g.relations {
			rounds := bits.Len(uint(p.g.dim(relation.left).cols)) - 1
			proof, ok := wire.readRelation(rounds)
			if !ok {
				return false
			}
			queries, valid := p.verifyRelation(t, i, proof)
			if !valid {
				return false
			}
			p.accumulate(i, queries, pending)
		}
	}
	t.absorb("committed-sumcheck", encoded[:wire.offset])
	if beforeOpenings != nil {
		beforeOpenings()
	}
	if p.folded {
		_, err := p.foldOpenings(t, statement, pending, nil, nil, &wire, nil)
		return err == nil && wire.offset == len(encoded)
	}
	for i, name := range p.g.order {
		parameters := p.tensorParameters(name)
		length := hiddenProofSize(bits.Len(uint(len(parameters.basis.g))) - 1)
		queries := pending[name]
		step := p.openingStep(len(queries))
		for start := 0; start < len(queries); start += step {
			opening := openingStatement(t, name, statement.TensorCommitments[i], queries[start:start+step])
			proof := wire.take(length)
			if proof == nil || !parameters.Verify(opening, proof) {
				return false
			}
		}
	}
	return wire.offset == len(encoded)
}
