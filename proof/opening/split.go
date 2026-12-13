package opening

import "fmt"

// NewSplitNine shares X and G across two low-rank products in one transcript.
// Inputs are unpadded row-major rank-nine factors.
func NewSplitNine(n, d int, batched bool) (*MatrixProofSystem, error) {
	p, err := NewMatrixProofSystem(MatrixConfig{Tokens: n, Width: d, Rank: 8, BatchOpenings: batched})
	if err != nil {
		return nil, err
	}
	g := &p.g
	g.name = "low_rank_8_plus_1"
	tail := projectionGraph(n, d, 1, true)
	suffix := func(name string) string {
		if name == "X" || name == "G" {
			return name
		}
		return name + "Tail"
	}
	for _, name := range tail.order[2:] {
		g.order = append(g.order, suffix(name))
		g.shapes[suffix(name)] = tail.shapes[name]
	}
	for _, op := range tail.relations {
		op.left.name = suffix(op.left.name)
		op.right.name = suffix(op.right.name)
		op.out = suffix(op.out)
		g.relations = append(g.relations, op)
	}
	return p, nil
}

func SplitNineFactors[T any](a, b []T) (headA, headB, tailA, tailB []T) {
	d := len(a) / 9
	headA, tailA = a[:8*d], a[8*d:]
	headB, tailB = make([]T, 8*d), make([]T, d)
	for i := 0; i < d; i++ {
		copy(headB[8*i:], b[9*i:9*i+8])
		tailB[i] = b[9*i+8]
	}
	return
}

func (p *MatrixProofSystem) splitInputs(values map[string][]scalar) error {
	d := p.g.shapes["A"].cols
	if len(values["A"]) != 9*d || len(values["B"]) != 9*d {
		return fmt.Errorf("expected rank-nine factors")
	}
	values["A"], values["B"], values["ATail"], values["BTail"] = SplitNineFactors(values["A"], values["B"])
	return nil
}
