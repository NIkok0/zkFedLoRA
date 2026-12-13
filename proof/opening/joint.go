package opening

import "math/bits"

const jointName = "low_rank_8_plus_1_joint_v1"
const paddedJointName = "low_rank_padded_joint_v1"

func (p *MatrixProofSystem) joint() bool {
	return p.layout != nil || p.g.name == jointName || p.g.name == paddedJointName
}

// NewJointPaddedNine is the matched rank-16 padding control for NewJointNine.
func NewJointPaddedNine(n, d int, batched bool) (*MatrixProofSystem, error) {
	p, err := NewMatrixProofSystem(MatrixConfig{Tokens: n, Width: d, Rank: 16, BatchOpenings: batched})
	if err != nil {
		return nil, err
	}
	p.g.name = paddedJointName
	return p, nil
}

// NewJointNine keeps the split graph and its tensor openings, grouping
// products only when they have the same summation domain.
func NewJointNine(n, d int, batched bool) (*MatrixProofSystem, error) {
	p, err := NewSplitNine(n, d, batched)
	if err != nil {
		return nil, err
	}
	p.g.name = jointName
	return p, nil
}

func (g graph) groups() [][]int {
	var groups [][]int
	bySize := map[int]int{}
	for i, r := range g.relations {
		n := g.dim(r.left).cols
		j, ok := bySize[n]
		if !ok {
			j = len(groups)
			bySize[n] = j
			groups = append(groups, nil)
		}
		groups[j] = append(groups[j], i)
	}
	return groups
}

type jointTerm struct {
	index             int
	u, v, left, right []scalar
	output, a, b      committedScalar
	weight            scalar
}

func (g graph) terms(t *transcript, ids []int) []jointTerm {
	t.integer("joint-count", len(ids))
	terms := make([]jointTerm, len(ids))
	for i, id := range ids {
		d := g.shapes[g.relations[id].out]
		terms[i].index = id
		*t, terms[i].u, terms[i].v = relationContext(*t, id, d.rows, d.cols)
	}
	return terms
}

// Fix every output commitment before drawing independent weights.
func mixOutputs(t *transcript, terms []jointTerm) committedScalar {
	var c committedScalar
	for _, q := range terms {
		t.group("joint-output", q.output.commitment)
	}
	for i := range terms {
		q := &terms[i]
		q.weight = t.challenge("joint-weight")
		c.value = maskResponse(c.value, q.output.value, q.weight)
		c.blind = maskResponse(c.blind, q.output.blind, q.weight)
		c.commitment = addPoint(c.commitment, scalePoint(q.output.commitment, q.weight))
	}
	return c
}

func (p *MatrixProofSystem) recordGroup(terms []jointTerm, x []scalar, pending map[string][]pendingOpening) {
	for _, q := range terms {
		r := p.g.relations[q.index]
		p.accumulate(q.index, relationQueries{
			points:      [3][]scalar{(ref{}).coordinates(q.u, q.v), r.left.coordinates(q.u, x), r.right.coordinates(x, q.v)},
			evaluations: [3]committedScalar{q.output, q.a, q.b},
		}, pending)
	}
}

func (p *MatrixProofSystem) proveJoint(t transcript, w map[string]matrix, pending map[string][]pendingOpening) ([]byte, error) {
	frame := []byte(privateMagic)
	var err error
	for _, ids := range p.g.groups() {
		terms := p.g.terms(&t, ids)
		for i := range terms {
			q := &terms[i]
			r := p.g.relations[q.index]
			q.output, err = p.parameters.commitScalar(inner(w[r.out].data, weights((ref{}).coordinates(q.u, q.v))))
			if err != nil {
				return nil, err
			}
			frame = appendPoints(frame, q.output.commitment)
			q.left, q.right = dotRestrictions(r.left.matrix(w), r.right.matrix(w), q.u, q.v)
		}
		current := mixOutputs(&t, terms)
		var x []scalar
		for len(terms[0].left) > 1 {
			var poly [3]scalar
			for _, q := range terms {
				f := roundPolynomial(q.left, q.right)
				for j := range poly {
					poly[j] = maskResponse(poly[j], f[j], q.weight)
				}
			}
			msg, next, r, err := p.parameters.proveRound(&t, current, poly)
			if err != nil {
				return nil, err
			}
			frame = appendPrivateRound(frame, msg)
			current = next
			x = append(x, r)
			for i := range terms {
				q := &terms[i]
				q.left, q.right = foldAdjacent(q.left, r), foldAdjacent(q.right, r)
			}
		}
		for i := range terms {
			q := &terms[i]
			q.a, err = p.parameters.commitScalar(q.left[0])
			if err != nil {
				return nil, err
			}
			q.b, err = p.parameters.commitScalar(q.right[0])
			if err != nil {
				return nil, err
			}
			frame = appendPoints(frame, q.a.commitment, q.b.commitment)
		}
		frame, err = p.parameters.proveDot(&t, frame, terms, current)
		if err != nil {
			return nil, err
		}
		p.recordGroup(terms, x, pending)
	}
	return frame, nil
}

func (p *MatrixProofSystem) verifyJoint(t transcript, wire *relationReader, pending map[string][]pendingOpening) bool {
	for _, ids := range p.g.groups() {
		terms := p.g.terms(&t, ids)
		for i := range terms {
			if !wire.point(&terms[i].output.commitment) {
				return false
			}
		}
		current := mixOutputs(&t, terms).commitment
		rounds := bits.Len(uint(p.g.dim(p.g.relations[ids[0]].left).cols)) - 1
		x := make([]scalar, rounds)
		for i := range x {
			var msg privateRound
			if !wire.readRound(&msg) {
				return false
			}
			var ok bool
			current, x[i], ok = p.parameters.verifyRound(&t, current, msg)
			if !ok {
				return false
			}
		}
		for i := range terms {
			if !wire.point(&terms[i].a.commitment) || !wire.point(&terms[i].b.commitment) {
				return false
			}
		}
		if !p.parameters.verifyDot(&t, wire, terms, current) {
			return false
		}
		p.recordGroup(terms, x, pending)
	}
	return true
}
