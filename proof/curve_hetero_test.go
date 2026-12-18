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
	rec "github.com/consensys/gnark/std/recursion/groth16"
)

var cases2105 = []string{"4444", "8888", "4455", "4488", "2458"}

func init() {
	if os.Getenv("SEEDS21019") == "1" {
		cases2105 = nil
		for seed := 27602; seed <= 27606; seed++ {
			cases2105 = append(cases2105, fmt.Sprintf("222224444444_%d", seed))
		}
	} else if os.Getenv("RANGE21013") == "1" {
		cases2105 = []string{"2222", "2444", "4444", "222224444444"}
	} else if os.Getenv("OPEN21012") == "1" {
		cases2105 = []string{"2222", "2224", "5222", "222224222252"}
	} else if os.Getenv("VARIABLE21011") == "1" {
		cases2105 = []string{"2222", "2444", "4444", "2458", "4488", "8888", "222224588888"}
	} else if os.Getenv("ABLATION21010") == "1" {
		cases2105 = []string{"spectral", "shuffle", "reverse", "balanced_random", "fixed"}
	} else if os.Getenv("ADAPTIVE2109") == "1" {
		cases2105 = []string{"fixed", "balanced", "random", "gradient", "spectral"}
	} else if os.Getenv("DYNAMIC2108") == "1" {
		cases2105 = []string{"245824582458", "245845828245", "245845822458", "245845555554", "245824584555"}
	} else if os.Getenv("BUDGET2107") == "1" {
		cases2105 = []string{"2458", "4582", "8245", "4555", "5554"}
	}
}
func retagSlot2107(name string) int {
	if policy2108(name, 0)[3] == '2' {
		return 0
	}
	return 3
}

type hetero2105 struct{ State stateNode210 }

func (c *hetero2105) Define(api frontend.API) error {
	if rank != 8 {
		return fmt.Errorf("capacity must be eight")
	}
	if err := c.State.Define(api); err != nil {
		return err
	}
	// Low byte of the first big-endian context limb, bound by the state hash.
	bits := api.ToBinary(c.State.Original[0], 128)
	if len(c.State.Core.Links) == 5 {
		for _, b := range bits[:8] {
			api.AssertIsEqual(b, 1)
		}
		return nil
	}
	for i, x := range c.State.Core.Node.Clients {
		lo, hi := bits[2*i], bits[2*i+1]
		// 00,01,10,11 encode capacities 2,4,5,8 respectively.
		masks := []frontend.Variable{api.Mul(api.Sub(1, lo), api.Sub(1, hi)), api.Sub(1, hi), api.Sub(1, api.Mul(lo, hi))}
		for j := 2; j < rank; j++ {
			mask := masks[0]
			if j == 4 {
				mask = masks[1]
			} else if j > 4 {
				mask = masks[2]
			}
			for k := 0; k < outputWidth; k++ {
				api.AssertIsEqual(api.Mul(mask, x.A[j*outputWidth+k]), 0)
			}
			for k := 0; k < inputWidth; k++ {
				api.AssertIsEqual(api.Mul(mask, x.B[k*rank+j]), 0)
			}
		}
	}
	return nil
}

// Bind a new tag and recompute the entire node authorization. The old
// state relation alone accepts this witness, so a failure isolates padding.
func retag2105(c stateNode210, i int) stateNode210 {
	limb := c.Original[0].(bls.Element)
	v := limb.BigInt(new(big.Int))
	if i >= 0 {
		v.SetBit(v, 2*i, 0)
		v.SetBit(v, 2*i+1, 0)
	}
	limb.SetBigInt(v)
	c.Original[0] = limb
	h := native.NewHasher()
	h.WriteElements(bls.NewElement(stateDomain210), bls.NewElement(c.Round.(uint64)), limb, c.Original[1].(bls.Element))
	ctx := h.SumDigest()
	c.Core.Node.RoundState[1] = ctx
	h = native.NewHasher()
	for _, v := range aggregationErrorHashShape(4, rank) {
		h.WriteElements(bls.NewElement(v))
	}
	h.WriteElements(c.Start.(bls.Element), ctx)
	for j, x := range c.Core.Inputs {
		h.WriteElements(bls.NewElement(c.Core.Node.ClientIDs[j].(uint64)), bls.NewElement(c.Core.Node.Weights[j].(uint64)), x.(bls.Element))
	}
	r := c.Core.Meta.(uint64) & ((1 << 28) - 1)
	h.WriteElements(c.Core.Output.(bls.Element), bls.NewElement(r*r))
	c.Core.Node.Authorization = h.SumDigest()
	return c
}

func TestHeteroInner2105(t *testing.T) {
	if os.Getenv("INNER2105") != "1" {
		t.Skip("offline")
	}
	field := inner292.ScalarField()
	for _, size := range []int{1, 5} {
		node, e := aggregationErrorForMode("low-rank", 4, rank)
		must295(t, e)
		shape := hetero2105{State: stateNode210{Core: compact296{Node: node, Links: make([]frontend.Variable, size)}}}
		base, e := frontend.Compile(field, r1cs.NewBuilder, &shape.State)
		must295(t, e)
		cs, e := frontend.Compile(field, r1cs.NewBuilder, &shape)
		must295(t, e)
		fmt.Println("shape", size, base.GetNbConstraints(), cs.GetNbConstraints(), cs.GetNbPublicVariables()-1)
		start := time.Now()
		pk, vk, e := groth16.Setup(cs)
		must295(t, e)
		fmt.Println("setup", size, time.Since(start))
		must295(t, save(fmt.Sprintf("key%d.vk", size), vk))
		for _, name := range cases2105 {
			must295(t, os.Chdir(name))
			if size == 1 {
				rankPlans2104(t)
			}
			for _, id := range []int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 19, 20, 21, 22, 23} {
				index, _, _ := stateCase210(id)
				if (index%5 == 4) != (size == 5) {
					continue
				}
				a := hetero2105{State: stateAssignment210(t, id)}
				// No lower capacity exists for an all-two group.
				if (id == 0 && policy2108(name, 0) != "2222") || id == 4 {
					slot := 3
					if size == 1 {
						slot = retagSlot2107(name)
					}
					bad := hetero2105{State: retag2105(a.State, slot)}
					w, e := frontend.NewWitness(&bad.State, field)
					must295(t, e)
					must295(t, base.IsSolved(w))
					w, e = frontend.NewWitness(&bad, field)
					must295(t, e)
					if cs.IsSolved(w) == nil {
						t.Fatal("accepted relabel", name, id)
					}
					fmt.Println("rejected", name, id)
				}
				full, e := frontend.NewWitness(&a, field)
				must295(t, e)
				pub, e := full.Public()
				must295(t, e)
				start = time.Now()
				p, e := groth16.Prove(cs, pk, full, rec.GetNativeProverOptions(outer292.ScalarField(), field))
				must295(t, e)
				elapsed := time.Since(start)
				must295(t, groth16.Verify(p, vk, pub, rec.GetNativeVerifierOptions(outer292.ScalarField(), field)))
				vec := pub.Vector().(bls.Vector)
				must295(t, save(fmt.Sprintf("node%d.pub", id), &vec))
				must295(t, save(fmt.Sprintf("node%d.proof", id), p))
				fmt.Println("verified", name, id, elapsed.Nanoseconds(), a.State.Core.Meta.(uint64)&((1<<28)-1))
			}
			must295(t, os.Chdir(".."))
		}
	}
}

func TestHeteroVerify2105(t *testing.T) {
	if os.Getenv("VERIFY2105") != "1" {
		t.Skip("offline")
	}
	key := groth16.NewVerifyingKey(outer292)
	must295(t, load("key3.vk", key))
	packets := make([][3]packet2101, len(cases2105))
	for i, name := range cases2105 {
		for j := 0; j < 3; j++ {
			p := packetFrom2101(t, fmt.Sprintf("%s_%d", name, j))
			if j > 0 && p.header != packets[i][0].header {
				t.Fatal("header")
			}
			must295(t, p.verify(key))
			packets[i][j] = p
		}
	}
	for i, name := range cases2105 {
		p := packets[i][0]
		if os.Getenv("SEEDS21019") == "1" {
			for j := 0; j < i; j++ {
				if p.header[1] == packets[j][0].header[1] {
					t.Fatal("repeated seed anchor")
				}
			}
		} else if p.header[1] != packets[0][0].header[1] {
			t.Fatal("warm state")
		}
		for j := range cases2105 {
			if i == j {
				continue
			}
			p.header = packets[j][0].header
			if p.verify(key) == nil {
				t.Fatal("wrong panel accepted")
			}
			fmt.Println("rejected", name, cases2105[j])
		}
	}
	for r := 0; r < 30; r++ {
		for j := range cases2105 {
			i := (j + r) % len(cases2105)
			p := packets[i][r%3]
			start := time.Now()
			err := p.verify(key)
			elapsed := time.Since(start)
			must295(t, err)
			fmt.Println("verify", cases2105[i], r, elapsed.Nanoseconds())
		}
	}
}

// A nonzero element in a padded A row or B column leaves BA unchanged
// when its partner is zero. Recompute both hashes before comparing solvers.
func TestPadding2105(t *testing.T) {
	if os.Getenv("PADDING2105") != "1" {
		t.Skip("offline")
	}
	field := inner292.ScalarField()
	node, e := aggregationErrorForMode("low-rank", 4, rank)
	must295(t, e)
	shape := hetero2105{State: stateNode210{Core: compact296{Node: node, Links: make([]frontend.Variable, 1)}}}
	base, e := frontend.Compile(field, r1cs.NewBuilder, &shape.State)
	must295(t, e)
	cs, e := frontend.Compile(field, r1cs.NewBuilder, &shape)
	must295(t, e)
	for _, name := range cases2105 {
		must295(t, os.Chdir(name))
		for id := 0; id < 24; id++ {
			if id >= 10 && id <= 18 {
				continue
			}
			index, _, _ := stateCase210(id)
			a := stateAssignment210(t, id)
			limb := a.Original[0].(bls.Element)
			expected := 0
			for i, r := range name {
				expected |= map[rune]int{'2': 0, '4': 1, '5': 2, '8': 3}[r] << (2 * i)
			}
			if index%5 == 4 {
				expected = 255
			}
			if int(limb.BigInt(new(big.Int)).Uint64()&255) != expected {
				t.Fatal("tag", name, id)
			}
		}
		fmt.Println("tags", name, 15)
		must295(t, os.Chdir(".."))
	}
	t.Chdir("2458")
	for i, r := range []int{2, 4, 5} {
		for _, factor := range []string{"A", "B"} {
			a := hetero2105{State: stateAssignment210(t, 0)}
			var w aggregationErrorWitness
			must295(t, readRoundJSON("2-v_proj-0.private", 1<<20, &w))
			x := w.Clients[i]
			if x.A[r*outputWidth] != 0 || x.B[r] != 0 {
				t.Fatal("expected zero pair")
			}
			if factor == "A" {
				x.A[r*outputWidth] = 1
			} else {
				x.B[r] = 1
			}
			z := &a.State.Core.Node.Clients[i]
			must295(t, fillAggregationFactors(z.A[:], z.B[:], x, rank))
			a.State.Core.Inputs[i] = hashAdapter377(x)
			a.State = retag2105(a.State, -1)
			plain, e := frontend.NewWitness(&a.State, field)
			must295(t, e)
			must295(t, base.IsSolved(plain))
			full, e := frontend.NewWitness(&a, field)
			must295(t, e)
			if cs.IsSolved(full) == nil {
				t.Fatal("padding accepted", r, factor)
			}
			fmt.Println("padding", r, factor, "rejected")
		}
	}
}
