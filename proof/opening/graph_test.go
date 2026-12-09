package opening

import "testing"

func TestAuthenticatedProjection(t *testing.T) {
	for _, shape := range [][3]int{{1, 1, 1}, {2, 4, 2}, {4, 2, 1}} {
		n, d, rank := shape[0], shape[1], shape[2]
		keys, err := newBasis(max(n*d, d*d))
		if err != nil {
			t.Fatal(err)
		}
		for _, lowRank := range []bool{false, true} {
			g := projectionGraph(n, d, rank, lowRank)
			witness := g.fillWitness(fixture(n, d, rank))
			all := g.commit(keys, witness)
			for _, batched := range []bool{false, true} {
				proof, err := g.prove(keys, all, witness, batched)
				if err != nil {
					t.Fatal(err)
				}
				if !g.verify(keys, all, proof, batched) {
					t.Fatalf("valid proof rejected: %v %s batched=%t", shape, g.name, batched)
				}
				original := proof.multiplications[0].output
				one := scalar{}
				one.SetOne()
				proof.multiplications[0].output.Add(&original, &one)
				if g.verify(keys, all, proof, batched) {
					t.Fatal("tampered sumcheck accepted")
				}
				proof.multiplications[0].output = original
				opening := &proof.openings[g.order[4]][0]
				original = opening.final
				opening.final.Add(&original, &one)
				if g.verify(keys, all, proof, batched) {
					t.Fatal("tampered opening accepted")
				}
				opening.final = original
				oldCommitment := all["GradB"]
				all["GradB"] = addPoint(oldCommitment, keys.q)
				if g.verify(keys, all, proof, batched) {
					t.Fatal("proof accepted with a changed tensor commitment")
				}
				all["GradB"] = oldCommitment
			}
		}
	}
}

func TestBadIntermediateRejected(t *testing.T) {
	g := projectionGraph(2, 4, 1, true)
	keys, err := newBasis(16)
	if err != nil {
		t.Fatal(err)
	}
	witness := g.fillWitness(fixture(2, 4, 1))
	one := scalar{}
	one.SetOne()
	witness["U"].data[0].Add(&witness["U"].data[0], &one)
	committed := g.commit(keys, witness)
	if _, err := g.prove(keys, committed, witness, true); err == nil {
		t.Fatal("prover accepted an invalid shared intermediate")
	}
}

func TestOpeningBoundToAllClaims(t *testing.T) {
	keys, err := newBasis(4)
	if err != nil {
		t.Fatal(err)
	}
	m := fixture(2, 2, 1)["X"]
	commitment := msm(keys.g, m.data)
	context := newTranscript("test")
	coordinates := context.coordinates("queries", 4)
	claims := []claim{
		{coordinates[:2], inner(m.data, weights(coordinates[:2]))},
		{coordinates[2:], inner(m.data, weights(coordinates[2:]))},
	}
	proof, err := keys.open(context, commitment, m.data, claims)
	if err != nil || !keys.verify(context, commitment, 4, claims, proof) {
		t.Fatalf("correct opening failed: %v", err)
	}
	claims[0], claims[1] = claims[1], claims[0]
	if keys.verify(context, commitment, 4, claims, proof) {
		t.Fatal("opening accepted under reordered claims")
	}
}
