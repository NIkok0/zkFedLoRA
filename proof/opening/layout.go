package opening

import (
	"fmt"
	"math/bits"
	"slices"
	"strconv"
)

// RankLayout uses nonincreasing power-of-two blocks. Only the last may
// contain zero padding. The logical rank and capacities are public.
type RankLayout struct {
	Tokens, Width, Rank int
	Blocks              []int
}

func blockName(name string, i int) string {
	if i == 0 || name == "X" || name == "G" {
		return name
	}
	return name + "_" + strconv.Itoa(i)
}

func (l RankLayout) graph() (graph, error) {
	if l.Rank < 1 || l.Rank > l.Width || len(l.Blocks) == 0 || len(l.Blocks) > maxHiddenClaims/2 {
		return graph{}, fmt.Errorf("invalid rank or block count")
	}
	remaining, prev := l.Rank, l.Width
	var g graph
	for i, b := range l.Blocks {
		if err := checkProjection(l.Tokens, l.Width, b, false); err != nil {
			return graph{}, err
		}
		if b > prev || remaining <= 0 {
			return graph{}, fmt.Errorf("unordered or redundant block")
		}
		remaining -= b
		prev = b
		part := projectionGraph(l.Tokens, l.Width, b, true)
		if i == 0 {
			g = part
			continue
		}
		for _, name := range part.order[2:] {
			key := blockName(name, i)
			g.order = append(g.order, key)
			g.shapes[key] = part.shapes[name]
		}
		for _, op := range part.relations {
			op.left.name = blockName(op.left.name, i)
			op.right.name = blockName(op.right.name, i)
			op.out = blockName(op.out, i)
			g.relations = append(g.relations, op)
		}
	}
	if remaining > 0 {
		return graph{}, fmt.Errorf("insufficient block capacity")
	}
	g.name = fmt.Sprintf("joint-layout-v1/%d/%v", l.Rank, l.Blocks)
	return g, nil
}

// NewJointLayout proves the block matrix products. Binding the logical
// factors and the padded zero coordinates requires the external bridge.
func NewJointLayout(l RankLayout) (*MatrixProofSystem, error) {
	l.Blocks = slices.Clone(l.Blocks)
	g, err := l.graph()
	if err != nil {
		return nil, err
	}
	p, err := NewHiddenParameters(l.Width * max(l.Tokens, l.Blocks[0]))
	if err != nil {
		return nil, err
	}
	return &MatrixProofSystem{g: g, parameters: p, batched: true, layout: &l}, nil
}

func (l RankLayout) inputs(v map[string][]scalar) error {
	a, b := v["A"], v["B"]
	if len(a) != l.Width*l.Rank || len(b) != len(a) {
		return fmt.Errorf("invalid logical factors")
	}
	offset := 0
	for i, size := range l.Blocks {
		used := min(size, l.Rank-offset)
		left, right := make([]scalar, size*l.Width), make([]scalar, size*l.Width)
		copy(left, a[offset*l.Width:(offset+used)*l.Width])
		for j := 0; j < l.Width; j++ {
			start := j*l.Rank + offset
			copy(right[j*size:], b[start:start+used])
		}
		v[blockName("A", i)], v[blockName("B", i)] = left, right
		offset += used
	}
	return nil
}

// Sizes counts serialized matrix proof and linked header bytes, excluding
// the arithmetic proof. It assumes the current 4-byte magic and BN254 codec.
func (l RankLayout) Sizes() (matrixBytes, headerBytes int, err error) {
	g, err := l.graph()
	if err != nil {
		return 0, 0, err
	}
	matrixBytes = len(privateMagic)
	for _, group := range g.groups() {
		n := len(group)
		rounds := bits.Len(uint(g.dim(g.relations[group[0]].left).cols)) - 1
		matrixBytes += relationBytes(rounds) - relationBytes(0) + (6*n+2)*32
	}
	for _, s := range g.shapes {
		matrixBytes += hiddenProofSize(bits.Len(uint(s.rows*s.cols)) - 1)
	}
	headerBytes = 12 + 32*(len(g.order)+4+max(l.Tokens, l.Blocks[0])*l.Width)
	return
}

// ChooseLayout minimizes matrix plus header bytes under the 64 KiB matrix
// cap, enumerating repeated sizes and partially filled final blocks.
func ChooseLayout(n, d, r int) (RankLayout, error) {
	return chooseLayout(n, d, r, false)
}

// ChooseBoundedLayout never allocates more total factor coordinates than
// ordinary single-block padding. It still minimizes transmitted bytes
// within this constraint, without treating bytes as a latency estimate.
func ChooseBoundedLayout(n, d, r int) (RankLayout, error) {
	return chooseLayout(n, d, r, true)
}

func chooseLayout(n, d, r int, bounded bool) (RankLayout, error) {
	if err := checkBenchmark(n, d, 1, 1); err != nil {
		return RankLayout{}, err
	}
	if r < 1 || r > d {
		return RankLayout{}, fmt.Errorf("invalid rank")
	}
	capacity := 1 << bits.Len(uint(r-1))
	// Each block has four width-by-block tensors, two token-by-block
	// tensors and two token-by-width deltas. A one-column block gives
	// a lower bound even when all Sumcheck groups are shared.
	logN, logD := bits.Len(uint(n))-1, bits.Len(uint(d))-1
	minBlock := 4*hiddenProofSize(logD) + 2*hiddenProofSize(logN) + 2*hiddenProofSize(logN+logD) + 6*6*32
	var best RankLayout
	cost := int(^uint(0) >> 1)
	var visit func([]int, int, int)
	visit = func(prefix []int, remaining, limit int) {
		for b := limit; b >= 1; b /= 2 {
			if bounded && r-remaining+b > capacity {
				continue
			}
			blocks := append(prefix, b)
			if remaining > b {
				if (len(blocks)+1)*minBlock < min(cost, 65537) {
					visit(blocks, remaining-b, b)
				}
				continue
			}
			l := RankLayout{n, d, r, blocks}
			m, h, err := l.Sizes()
			if err == nil && m <= 65536 && m+h < cost {
				cost = m + h
				best = l
				best.Blocks = slices.Clone(blocks)
			}
		}
	}
	visit(nil, r, d)
	if best.Blocks == nil {
		return best, fmt.Errorf("no layout fits")
	}
	return best, nil
}
