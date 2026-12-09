package opening

import (
	"fmt"
	"math/bits"
)

type matrix struct {
	rows, cols int
	data       []scalar
}

func newMatrix(rows, cols int) matrix {
	return matrix{rows, cols, make([]scalar, rows*cols)}
}

func (m matrix) transpose() matrix {
	result := newMatrix(m.cols, m.rows)
	for i := 0; i < m.rows; i++ {
		for j := 0; j < m.cols; j++ {
			result.data[j*m.rows+i] = m.data[i*m.cols+j]
		}
	}
	return result
}

func (m matrix) multiply(right matrix) matrix {
	result := newMatrix(m.rows, right.cols)
	var product scalar
	for i := 0; i < m.rows; i++ {
		for j := 0; j < right.cols; j++ {
			out := &result.data[i*right.cols+j]
			for k := 0; k < m.cols; k++ {
				out.Add(out, product.Mul(&m.data[i*m.cols+k], &right.data[k*right.cols+j]))
			}
		}
	}
	return result
}

type ref struct {
	name      string
	transpose bool
}

func (r ref) matrix(witness map[string]matrix) matrix {
	m := witness[r.name]
	if r.transpose {
		return m.transpose()
	}
	return m
}

func (r ref) coordinates(row, col []scalar) []scalar {
	if r.transpose {
		row, col = col, row
	}
	return append(append(make([]scalar, 0, len(row)+len(col)), col...), row...)
}

func (r ref) query(row, col []scalar, result scalar) claim {
	return claim{r.coordinates(row, col), result}
}

type multiplication struct {
	left, right ref
	out         string
}

type dimensions struct{ rows, cols int }

type graph struct {
	name      string
	order     []string
	shapes    map[string]dimensions
	relations []multiplication
}

func projectionGraph(n, d, r int, lowRank bool) graph {
	shapes := map[string]dimensions{
		"X": {n, d}, "G": {n, d}, "A": {r, d}, "B": {d, r},
		"DeltaY": {n, d}, "GradA": {r, d}, "GradB": {d, r}, "DeltaX": {n, d},
	}
	g := graph{"dense", []string{"X", "G", "A", "B"}, shapes, nil}
	direct := func(name string) ref { return ref{name, false} }
	transposed := func(name string) ref { return ref{name, true} }
	if lowRank {
		g.name = "low_rank"
		shapes["U"], shapes["V"] = dimensions{n, r}, dimensions{n, r}
		g.order = append(g.order, "U", "V")
		g.relations = []multiplication{
			{direct("X"), direct("B"), "U"},
			{direct("G"), transposed("A"), "V"},
			{direct("U"), direct("A"), "DeltaY"},
			{transposed("U"), direct("G"), "GradA"},
			{transposed("X"), direct("V"), "GradB"},
			{direct("V"), transposed("B"), "DeltaX"},
		}
	} else {
		shapes["DeltaW"], shapes["GradW"] = dimensions{d, d}, dimensions{d, d}
		g.order = append(g.order, "DeltaW", "GradW")
		g.relations = []multiplication{
			{direct("B"), direct("A"), "DeltaW"},
			{transposed("X"), direct("G"), "GradW"},
			{direct("X"), direct("DeltaW"), "DeltaY"},
			{transposed("B"), direct("GradW"), "GradA"},
			{direct("GradW"), transposed("A"), "GradB"},
			{direct("G"), transposed("DeltaW"), "DeltaX"},
		}
	}
	g.order = append(g.order, "DeltaY", "GradA", "GradB", "DeltaX")
	return g
}

func (g graph) fillWitness(inputs map[string]matrix) map[string]matrix {
	witness := make(map[string]matrix, len(g.order))
	for name, input := range inputs {
		witness[name] = input
	}
	for _, relation := range g.relations {
		witness[relation.out] = relation.left.matrix(witness).multiply(relation.right.matrix(witness))
	}
	return witness
}

func (g graph) dim(r ref) dimensions {
	shape := g.shapes[r.name]
	if r.transpose {
		shape.rows, shape.cols = shape.cols, shape.rows
	}
	return shape
}

type matProof struct {
	output      scalar
	rounds      [][3]scalar
	left, right scalar
}

func (p matProof) bytes() int {
	return (3 + 3*len(p.rounds)) * 32
}

type graphProof struct {
	multiplications []matProof
	openings        map[string][]ipaProof
}

func (p graphProof) bytes() (sumcheck, openings int) {
	for _, proof := range p.multiplications {
		sumcheck += proof.bytes()
	}
	for _, proofs := range p.openings {
		for _, proof := range proofs {
			openings += proof.bytes()
		}
	}
	return sumcheck, openings
}

type commitments map[string]point

func (g graph) context(all commitments) transcript {
	t := newTranscript("graph")
	t.absorb("route", []byte(g.name))
	for _, name := range g.order {
		shape := g.shapes[name]
		t.absorb("tensor", []byte(name))
		t.integer("rows", shape.rows)
		t.integer("cols", shape.cols)
		t.group("commitment", all[name])
	}
	return t
}

func dotRestrictions(a, b matrix, u, v []scalar) ([]scalar, []scalar) {
	uWeights, vWeights := weights(u), weights(v)
	left, right := make([]scalar, a.cols), make([]scalar, b.rows)
	var product scalar
	for k := 0; k < a.cols; k++ {
		for i, weight := range uWeights {
			left[k].Add(&left[k], product.Mul(&weight, &a.data[i*a.cols+k]))
		}
		for j, weight := range vWeights {
			right[k].Add(&right[k], product.Mul(&weight, &b.data[k*b.cols+j]))
		}
	}
	return left, right
}

func roundPolynomial(a, b []scalar) [3]scalar {
	var poly [3]scalar
	var da, db, product scalar
	for i := 0; i < len(a); i += 2 {
		da.Sub(&a[i+1], &a[i])
		db.Sub(&b[i+1], &b[i])
		poly[0].Add(&poly[0], product.Mul(&a[i], &b[i]))
		poly[1].Add(&poly[1], product.Mul(&da, &b[i]))
		poly[1].Add(&poly[1], product.Mul(&a[i], &db))
		poly[2].Add(&poly[2], product.Mul(&da, &db))
	}
	return poly
}

func foldAdjacent(values []scalar, challenge scalar) []scalar {
	result := make([]scalar, len(values)/2)
	var delta scalar
	for i := range result {
		delta.Sub(&values[2*i+1], &values[2*i])
		result[i].Add(&values[2*i], delta.Mul(&delta, &challenge))
	}
	return result
}

func relationContext(t transcript, index int, rows, cols int) (transcript, []scalar, []scalar) {
	t.integer("matrix-relation", index)
	u := t.coordinates("output-rows", bits.Len(uint(rows))-1)
	v := t.coordinates("output-cols", bits.Len(uint(cols))-1)
	return t, u, v
}

func polyChallenge(t *transcript, poly [3]scalar) scalar {
	for _, value := range poly {
		t.field("sumcheck-polynomial", value)
	}
	return t.challenge("sumcheck-fold")
}

func proveMultiply(t transcript, index int, a, b, c matrix) matProof {
	t, u, v := relationContext(t, index, c.rows, c.cols)
	out := ref{}.query(u, v, scalar{})
	proof := matProof{output: inner(c.data, weights(out.at))}
	t.field("output", proof.output)
	left, right := dotRestrictions(a, b, u, v)
	for len(left) > 1 {
		poly := roundPolynomial(left, right)
		challenge := polyChallenge(&t, poly)
		proof.rounds = append(proof.rounds, poly)
		left, right = foldAdjacent(left, challenge), foldAdjacent(right, challenge)
	}
	proof.left, proof.right = left[0], right[0]
	return proof
}

func (g graph) relationClaims(t transcript, index int, proof matProof, queries map[string][]claim) bool {
	relation := g.relations[index]
	output := g.shapes[relation.out]
	shared := g.dim(relation.left).cols
	if len(proof.rounds) != bits.Len(uint(shared))-1 {
		return false
	}
	t, u, v := relationContext(t, index, output.rows, output.cols)
	t.field("output", proof.output)
	current := proof.output
	foldedAt := make([]scalar, 0, len(proof.rounds))
	for _, poly := range proof.rounds {
		var sum scalar
		sum.Double(&poly[0])
		sum.Add(&sum, &poly[1]).Add(&sum, &poly[2])
		if !current.Equal(&sum) {
			return false
		}
		x := polyChallenge(&t, poly)
		foldedAt = append(foldedAt, x)
		current.Mul(&poly[2], &x).Add(&current, &poly[1])
		current.Mul(&current, &x).Add(&current, &poly[0])
	}
	var product scalar
	if !current.Equal(product.Mul(&proof.left, &proof.right)) {
		return false
	}
	queries[relation.out] = append(queries[relation.out], (ref{}).query(u, v, proof.output))
	queries[relation.left.name] = append(queries[relation.left.name], relation.left.query(u, foldedAt, proof.left))
	queries[relation.right.name] = append(queries[relation.right.name], relation.right.query(foldedAt, v, proof.right))
	return true
}

func openingGroups(queries []claim, batched bool) [][]claim {
	if batched {
		return [][]claim{queries}
	}
	groups := make([][]claim, len(queries))
	for i := range queries {
		groups[i] = queries[i : i+1]
	}
	return groups
}

func (g graph) prove(p basis, all commitments, witness map[string]matrix, batched bool) (graphProof, error) {
	result := graphProof{openings: make(map[string][]ipaProof, len(g.order))}
	t := g.context(all)
	queries := make(map[string][]claim, len(g.order))
	for i, spec := range g.relations {
		proof := proveMultiply(t, i, spec.left.matrix(witness), spec.right.matrix(witness), witness[spec.out])
		if !g.relationClaims(t, i, proof, queries) {
			return graphProof{}, fmt.Errorf("invalid matrix multiplication: %s", spec.out)
		}
		result.multiplications = append(result.multiplications, proof)
	}
	for _, name := range g.order {
		local := t
		local.absorb("opening-tensor", []byte(name))
		for _, group := range openingGroups(queries[name], batched) {
			proof, err := p.open(local, all[name], witness[name].data, group)
			if err != nil {
				return graphProof{}, err
			}
			result.openings[name] = append(result.openings[name], proof)
		}
	}
	return result, nil
}

func (g graph) verify(p basis, all commitments, proof graphProof, batched bool) bool {
	if len(proof.multiplications) != len(g.relations) || len(all) != len(g.order) || len(proof.openings) != len(g.order) {
		return false
	}
	t := g.context(all)
	queries := make(map[string][]claim, len(g.order))
	for i, check := range proof.multiplications {
		if !g.relationClaims(t, i, check, queries) {
			return false
		}
	}
	for _, name := range g.order {
		commitment, exists := all[name]
		if !exists {
			return false
		}
		shape := g.shapes[name]
		local := t
		local.absorb("opening-tensor", []byte(name))
		groups, openings := openingGroups(queries[name], batched), proof.openings[name]
		if len(openings) != len(groups) {
			return false
		}
		for i, group := range groups {
			if !p.verify(local, commitment, shape.rows*shape.cols, group, openings[i]) {
				return false
			}
		}
	}
	return true
}
