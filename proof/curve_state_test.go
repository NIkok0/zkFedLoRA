//go:build zkfed_width64 && zkfed_rank5 && zkfed_packed_statement

package main

import (
	"fmt"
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

const stateDomain210 = 0x5a464c323130

type stateNode210 struct {
	Core     compact296
	Start    frontend.Variable `gnark:",public"`
	Round    frontend.Variable `gnark:",public"`
	Initial  aggregationFactors
	Original [2]frontend.Variable
}

func (c *stateNode210) Define(api frontend.API) error {
	return c.bind21012(api, true)
}

func (c *stateNode210) bind21012(api frontend.API, open bool) error {
	if err := c.Core.Define(api); err != nil {
		return err
	}
	h, err := poseidon2.New(api)
	if err != nil {
		return err
	}
	if open {
		h.Write(statementAdapterDomain)
		h.Write(circuitStatementTensor(api, tensor{c.Initial.A[:], rank, outputWidth})...)
		h.Write(circuitStatementTensor(api, tensor{c.Initial.B[:], inputWidth, rank})...)
		api.AssertIsEqual(h.Sum(), c.Start)
	}
	api.AssertIsEqual(c.Core.Node.RoundState[0], c.Start)
	h.Reset()
	api.ToBinary(c.Round, 32)
	for _, limb := range c.Original {
		api.ToBinary(limb, 128)
	}
	h.Write(stateDomain210, c.Round, c.Original[0], c.Original[1])
	api.AssertIsEqual(h.Sum(), c.Core.Node.RoundState[1])
	return nil
}

// 0..9 honest. Subsequent entries are valid proofs for adverse compositions.
func stateCase210(id int) (index, startRound int, variant string) {
	index = id
	variant = "valid"
	switch {
	case id >= 10 && id <= 12:
		index = 4
		variant = []string{"disconnect", "weight", "budget"}[id-10]
	case id >= 13 && id <= 17:
		index = id - 8 // round 3 initialized from round 1
	case id >= 19:
		index = id - 9 // extended trajectory after the nine negative fixtures
	case id == 18:
		index = 4 // each round fits but the total exceeds the window budget
	}
	startRound = 2 + index/5
	if id >= 13 && id <= 17 {
		startRound = 2
	}
	return
}

func stateAssignment210(t *testing.T, id int) stateNode210 {
	index, startRound, variant := stateCase210(id)
	size := 1
	if index%5 == 4 {
		size = 5
	}
	a := assignment296(t, index, variant, size)
	var initial roundAdapter
	must295(t, readRoundJSON(fmt.Sprintf("start-%d-%d.private", startRound, index%5), 1<<20, &initial))
	s := hashAdapter377(initial)
	round := uint64(2 + index/5)
	c := stateNode210{Core: a, Start: s, Round: round, Original: a.Node.RoundState}
	must295(t, fillAggregationFactors(c.Initial.A[:], c.Initial.B[:], initial, rank))
	h := native.NewHasher()
	h.WriteElements(bls.NewElement(stateDomain210), bls.NewElement(round), c.Original[0].(bls.Element), c.Original[1].(bls.Element))
	context := h.SumDigest()
	c.Core.Node.RoundState = [2]frontend.Variable{s, context}
	meta := a.Meta.(uint64)
	if id == 18 {
		meta = meta&^uint64((1<<28)-1) | 90000000
		c.Core.Meta = meta
		c.Core.Node.Threshold = uint64(90000000 * 90000000)
	}
	r := meta & ((1 << 28) - 1)
	h = native.NewHasher()
	for _, v := range aggregationErrorHashShape(4, rank) {
		h.WriteElements(bls.NewElement(v))
	}
	h.WriteElements(s, context)
	for j, x := range a.Inputs {
		h.WriteElements(bls.NewElement(a.Node.ClientIDs[j].(uint64)), bls.NewElement(a.Node.Weights[j].(uint64)), x.(bls.Element))
	}
	h.WriteElements(a.Output.(bls.Element), bls.NewElement(r*r))
	c.Core.Node.Authorization = h.SumDigest()
	return c
}

func TestStateInner210(t *testing.T) {
	if os.Getenv("STATE210") != "inner" {
		t.Skip("offline")
	}
	matched := os.Getenv("MATCH2104") == "1"
	if matched {
		rankPlans2104(t)
	}
	field := inner292.ScalarField()
	for _, size := range []int{1, 5} {
		c, err := aggregationErrorForMode("low-rank", 4, rank)
		must295(t, err)
		shape := stateNode210{Core: compact296{Node: c, Links: make([]frontend.Variable, size)}}
		cs, err := frontend.Compile(field, r1cs.NewBuilder, &shape)
		must295(t, err)
		fmt.Println("links", size, "constraints", cs.GetNbConstraints(), "public", cs.GetNbPublicVariables()-1)
		if cs.GetNbPublicVariables() != size+5 {
			t.Fatal("arity")
		}
		start := time.Now()
		pk, vk, err := groth16.Setup(cs)
		must295(t, err)
		fmt.Println("setup", size, time.Since(start))
		must295(t, save(fmt.Sprintf("key%d.vk", size), vk))
		count := 19
		if os.Getenv("WINDOW2101") == "1" {
			count = 44
		}
		if matched {
			count = 24
		}
		for id := 0; id < count; id++ {
			if matched && (id >= 10 && id <= 12 || id == 18) {
				continue
			}
			index, _, _ := stateCase210(id)
			if (index%5 == 4) != (size == 5) {
				continue
			}
			a := stateAssignment210(t, id)
			if id == 0 || id == 4 {
				bad := a
				bad.Initial.A[0] = a.Initial.A[0].(int64) + 1
				w, err := frontend.NewWitness(&bad, field)
				must295(t, err)
				if cs.IsSolved(w) == nil {
					t.Fatal("initial opening")
				}
				bad = a
				bad.Round = 3
				w, err = frontend.NewWitness(&bad, field)
				must295(t, err)
				if cs.IsSolved(w) == nil {
					t.Fatal("round label")
				}
				fmt.Println("rejected opening and round changes", id)
			}
			full, err := frontend.NewWitness(&a, field)
			must295(t, err)
			pub, err := full.Public()
			must295(t, err)
			vec := pub.Vector().(bls.Vector)
			if vec[0] != a.Core.Node.Authorization.(bls.Element) || vec[len(vec)-2] != a.Start.(bls.Element) || vec[len(vec)-1] != bls.NewElement(a.Round.(uint64)) {
				t.Fatal("public order")
			}
			start = time.Now()
			p, err := groth16.Prove(cs, pk, full, rec.GetNativeProverOptions(outer292.ScalarField(), field))
			must295(t, err)
			elapsed := time.Since(start)
			verifyStart := time.Now()
			must295(t, groth16.Verify(p, vk, pub, rec.GetNativeVerifierOptions(outer292.ScalarField(), field)))
			if matched {
				fmt.Println("inner_verify_ns", id, time.Since(verifyStart).Nanoseconds())
			}
			fmt.Println("verified", id, elapsed, "radius", a.Core.Meta.(uint64)&((1<<28)-1))
			must295(t, save(fmt.Sprintf("node%d.proof", id), p))
			must295(t, save(fmt.Sprintf("node%d.pub", id), &vec))
			if matched {
				info, e := os.Stat(fmt.Sprintf("node%d.proof", id))
				must295(t, e)
				fmt.Println("inner_bytes", id, info.Size())
			}
		}
	}
}
