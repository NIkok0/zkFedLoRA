//go:build zkfed_width64 && zkfed_rank5 && zkfed_packed_statement

package main

import (
	"fmt"
	"math/big"
	"os"
	"testing"
	"time"

	bls "github.com/consensys/gnark-crypto/ecc/bls12-377/fr"
	native "github.com/consensys/gnark-crypto/ecc/bls12-377/fr/poseidon2"
	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
	"github.com/consensys/gnark/std/hash/poseidon2"
	rec "github.com/consensys/gnark/std/recursion/groth16"
)

const radius295 = (16 * (1 << 32)) / 500
const (
	auth295 = iota
	first295
	second295
	third295
	fourth295
	output295
	weight295
	base295
	bound295
	width295
)

// The original authorization binds state, IDs, weights, all five adapter
// commitments and the squared bound. Open it again with the public links.
type linkedNode295 struct {
	Node   aggregationErrorCircuit
	Inputs [4]frontend.Variable `gnark:",public"`
	Output frontend.Variable    `gnark:",public"`
	Weight frontend.Variable    `gnark:",public"`
	Base   frontend.Variable    `gnark:",public"`
	Radius frontend.Variable    `gnark:",public"`
}

func (c *linkedNode295) Define(api frontend.API) error {
	if err := c.Node.Define(api); err != nil {
		return err
	}
	h, err := poseidon2.New(api)
	if err != nil {
		return err
	}
	for _, v := range aggregationErrorHashShape(4, rank) {
		h.Write(v)
	}
	h.Write(c.Node.RoundState[:]...)
	for j, x := range c.Inputs {
		id := api.Add(c.Base, j+1)
		api.AssertIsEqual(c.Node.ClientIDs[j], id)
		api.AssertIsEqual(c.Node.Weights[j], c.Weight)
		h.Write(id, c.Weight, x)
	}
	api.ToBinary(c.Radius, 28)
	api.AssertIsEqual(c.Node.Threshold, api.Mul(c.Radius, c.Radius))
	h.Write(c.Output, c.Node.Threshold)
	api.AssertIsEqual(h.Sum(), c.Node.Authorization)
	return nil
}

func must295(t *testing.T, e error) {
	t.Helper()
	if e != nil {
		t.Fatal(e)
	}
}

func linkedAssignment295(t *testing.T, index int, variant string) linkedNode295 {
	node := assignment377(t, index)
	var w aggregationErrorWitness
	must295(t, readRoundJSON(fmt.Sprintf("%d-v_proj-%d.private", 2+index/5, index%5), 1<<20, &w))
	r := new(big.Int).Sqrt(node.Threshold.(*big.Int)).Uint64()
	switch variant {
	case "disconnect":
		// A and B both change sign. The product is identical, the adapter is not.
		for _, v := range [][]int64{w.Clients[0].A, w.Clients[0].B} {
			for j := range v {
				v[j] = -v[j]
			}
		}
		must295(t, fillAggregationFactors(node.Clients[0].A[:], node.Clients[0].B[:], w.Clients[0], rank))
	case "weight":
		for j := range node.Weights {
			node.Weights[j] = uint64(1)
		}
	case "budget":
		r = radius295
		node.Threshold = new(big.Int).SetUint64(r * r)
	case "valid":
	default:
		t.Fatal("unknown variant")
	}
	c := linkedNode295{Node: node, Weight: node.Weights[0], Base: node.ClientIDs[0].(uint64) - 1, Radius: r}
	h := native.NewHasher()
	for _, v := range aggregationErrorHashShape(4, rank) {
		h.WriteElements(bls.NewElement(v))
	}
	for _, v := range node.RoundState {
		h.WriteElements(v.(bls.Element))
	}
	for j, x := range w.Clients {
		z := hashAdapter377(x)
		c.Inputs[j] = z
		h.WriteElements(bls.NewElement(node.ClientIDs[j].(uint64)), bls.NewElement(node.Weights[j].(uint64)), z)
	}
	out := hashAdapter377(w.Candidate)
	c.Output = out
	h.WriteElements(out, bls.NewElement(r*r))
	auth := h.SumDigest()
	if variant == "valid" && auth != node.Authorization.(bls.Element) {
		t.Fatal("authorization mismatch")
	}
	c.Node.Authorization = auth
	return c
}

func TestInner295(t *testing.T) {
	if os.Getenv("LINK295") != "inner" {
		t.Skip("offline")
	}
	c, err := aggregationErrorForMode("low-rank", 4, 5)
	must295(t, err)
	field := inner292.ScalarField()
	cs, err := frontend.Compile(field, r1cs.NewBuilder, &linkedNode295{Node: c})
	must295(t, err)
	fmt.Println("inner constraints", cs.GetNbConstraints(), "public", cs.GetNbPublicVariables()-1)
	if cs.GetNbPublicVariables() != width295+1 {
		t.Fatal("arity")
	}
	start := time.Now()
	pk, vk, err := groth16.Setup(cs)
	must295(t, err)
	fmt.Println("setup", time.Since(start))
	must295(t, save("link.vk", vk))
	for i := 0; i < 13; i++ {
		idx, variant := i, "valid"
		if i >= 10 {
			idx = 4
			variant = []string{"disconnect", "weight", "budget"}[i-10]
		}
		a := linkedAssignment295(t, idx, variant)
		full, err := frontend.NewWitness(&a, field)
		must295(t, err)
		pub, err := full.Public()
		must295(t, err)
		v := pub.Vector().(bls.Vector)
		if v[0] != a.Node.Authorization.(bls.Element) || v[output295] != a.Output.(bls.Element) {
			t.Fatal("public order")
		}
		start = time.Now()
		proof, err := groth16.Prove(cs, pk, full, rec.GetNativeProverOptions(outer292.ScalarField(), field))
		must295(t, err)
		elapsed := time.Since(start)
		must295(t, groth16.Verify(proof, vk, pub, rec.GetNativeVerifierOptions(outer292.ScalarField(), field)))
		fmt.Println("verified", i, variant, elapsed, "radius", a.Radius)
		must295(t, save(fmt.Sprintf("node%d.proof", i), proof))
		must295(t, save(fmt.Sprintf("node%d.pub", i), &v))
	}
}
