//go:build zkfed_width64 && zkfed_rank5 && zkfed_packed_statement

package main

import (
	"fmt"
	"math/bits"
	"os"
	"testing"

	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
	rec "github.com/consensys/gnark/std/recursion/groth16"
)

type signed21013 struct{ V [4]frontend.Variable }

func (c *signed21013) Define(api frontend.API) error {
	checkFactors21013(api, aggregationOutputFactors{c.V[:1], c.V[1:2]}, aggregationOutputFactors{c.V[2:3], c.V[3:]})
	return nil
}

func TestSigned21013(t *testing.T) {
	if os.Getenv("RANGE21013") != "1" {
		t.Skip("offline")
	}
	field := inner292.ScalarField()
	cs, e := frontend.Compile(field, r1cs.NewBuilder, &signed21013{})
	must295(t, e)
	pk, vk, e := groth16.Setup(cs)
	must295(t, e)
	bias := int64(statementValueBias)
	for i := 0; i < 4; i++ {
		for _, v := range []int64{-bias - 1, -bias, bias - 1, bias} {
			a := signed21013{V: [4]frontend.Variable{0, 0, 0, 0}}
			a.V[i] = v
			w, e := frontend.NewWitness(&a, field)
			must295(t, e)
			p, e := groth16.Prove(cs, pk, w, rec.GetNativeProverOptions(outer292.ScalarField(), field))
			if v < -bias || v >= bias {
				if e == nil {
					t.Fatal("accepted invalid signed digit", i, v)
				}
				fmt.Println("rejected", i, v)
				continue
			}
			must295(t, e)
			pub, e := w.Public()
			must295(t, e)
			must295(t, groth16.Verify(p, vk, pub, rec.GetNativeVerifierOptions(outer292.ScalarField(), field)))
			fmt.Println("accepted", i, v)
		}
	}
}

// Compile only. An all-two zero-extended fixture supplies template dimensions.
func TestRangeShapes21013(t *testing.T) {
	if os.Getenv("RANGE21013") != "1" {
		t.Skip("offline")
	}
	must295(t, os.Chdir("2222"))
	defer os.Chdir("..")
	for _, cap := range []int{11, 16, 19, 24} {
		for _, batch := range []bool{false, true} {
			s := stateAssignment210(t, 0)
			var b budget2107
			var e error
			switch cap {
			case 19:
				b, e = pack2107("2458", s)
			case 24:
				b, e = pack21011("4488", s, cap)
			default:
				b, e = pack21011("2222", s, cap)
			}
			must295(t, e)
			l := &leaf21012{Core: b.State.Core, Start: s.Start, Round: s.Round, Original: s.Original, Packed: b.Packed, Batch: batch}
			cs, e := frontend.Compile(inner292.ScalarField(), r1cs.NewBuilder, l)
			must295(t, e)
			n := cs.GetNbConstraints()
			fmt.Println("capacity", cap, batch, n, 1<<bits.Len(uint(n+cs.GetNbPublicVariables()-1)))
		}
	}
}
