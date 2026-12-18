//go:build zkfed_width64 && zkfed_rank5 && zkfed_packed_statement

package main

import (
	"fmt"
	"math/bits"
	"os"
	"slices"
	"testing"
	"time"

	bls "github.com/consensys/gnark-crypto/ecc/bls12-377/fr"
	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/constraint"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
	rec "github.com/consensys/gnark/std/recursion/groth16"
)

type prover21012 struct {
	cs constraint.ConstraintSystem
	pk groth16.ProvingKey
	vk groth16.VerifyingKey
}

func setup21012(t *testing.T, mode, path string, c frontend.Circuit) prover21012 {
	cs, e := frontend.Compile(inner292.ScalarField(), r1cs.NewBuilder, c)
	must295(t, e)
	n := cs.GetNbConstraints()
	fmt.Println("shape", mode, n, cs.GetNbSecretVariables(), cs.GetNbPublicVariables()-1, 1<<bits.Len(uint(n+cs.GetNbPublicVariables()-1)))
	start := time.Now()
	pk, vk, e := groth16.Setup(cs)
	must295(t, e)
	fmt.Println("setup", mode, time.Since(start).Nanoseconds())
	must295(t, save(path, vk))
	return prover21012{cs, pk, vk}
}
func (p prover21012) check(t *testing.T, c frontend.Circuit, ok bool) {
	w, e := frontend.NewWitness(c, inner292.ScalarField())
	must295(t, e)
	if (p.cs.IsSolved(w) == nil) != ok {
		t.Fatal("unexpected satisfaction", ok)
	}
}
func (p prover21012) prove(t *testing.T, c frontend.Circuit, prefix string, id int, wrong groth16.VerifyingKey) (bls.Vector, int64) {
	field := inner292.ScalarField()
	w, e := frontend.NewWitness(c, field)
	must295(t, e)
	pub, e := w.Public()
	must295(t, e)
	start := time.Now()
	proof, e := groth16.Prove(p.cs, p.pk, w, rec.GetNativeProverOptions(outer292.ScalarField(), field))
	elapsed := time.Since(start).Nanoseconds()
	must295(t, e)
	verify := func(k groth16.VerifyingKey) error {
		return groth16.Verify(proof, k, pub, rec.GetNativeVerifierOptions(outer292.ScalarField(), field))
	}
	must295(t, verify(p.vk))
	if wrong != nil && verify(wrong) == nil {
		t.Fatal("wrong key")
	}
	vec := pub.Vector().(bls.Vector)
	if prefix == "node" {
		must295(t, save(fmt.Sprintf("node%d.pub", id), &vec))
	}
	must295(t, save(fmt.Sprintf("%s%d.proof", prefix, id), proof))
	return vec, elapsed
}

func TestPair21012(t *testing.T) {
	if os.Getenv("OPEN21012") != "1" {
		t.Skip("offline")
	}
	baseline, optimized, capacity := "full11", "root11", 11
	if os.Getenv("RANGE21013") == "1" {
		baseline, optimized, capacity = "compact", "batch", 16
	}
	for _, name := range cases2105 {
		must295(t, os.Chdir(name))
		rankPlans2104(t)
		must295(t, os.Chdir(".."))
	}
	must295(t, os.Chdir(cases2105[0]))
	rootShape := &hetero2105{State: stateAssignment210(t, 4)}
	a := variant21012(t, "2222", baseline, 0)
	b := variant21012(t, "2222", optimized, 0)
	must295(t, os.Chdir(".."))
	root := setup21012(t, "root", "key5.vk", rootShape)
	full := setup21012(t, "full", "key1.vk", a)
	leaf := setup21012(t, "leaf", "budget.vk", b)
	order := 0
	for _, name := range cases2105 {
		must295(t, os.Chdir(name))
		for _, id := range []int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 19, 20, 21, 22, 23} {
			idx, num, _ := stateCase210(id)
			s := stateAssignment210(t, id)
			radius := s.Core.Meta.(uint64) & ((1 << 28) - 1)
			if idx%5 == 4 {
				_, ns := root.prove(t, &hetero2105{State: s}, "node", id, nil)
				fmt.Println("root", name, id, ns, radius)
				broken := s
				broken.Initial.A[0] = int64(1) << 40
				root.check(t, &hetero2105{State: broken}, false)
				continue
			}
			policy := policy2108(name, id)
			fullW := variant21012(t, policy, baseline, id)
			leafW := variant21012(t, policy, optimized, id)
			if idx%5 == 0 {
				r := radius2106(t, num)
				for _, v := range []uint64{r, r - 1} {
					x := stateAssignment210(t, id)
					x.Core.Meta = x.Core.Meta.(uint64)&^uint64((1<<28)-1) | v
					x.Core.Node.Threshold = v * v
					y, e := pack21011(policy, retag2105(x, -1), capacity)
					must295(t, e)
					if capacity == 11 {
						full.check(t, &y, v == r)
					} else {
						ref := *fullW.(*leaf21012)
						ref.Core = y.State.Core
						full.check(t, &ref, v == r)
					}
					short := *leafW.(*leaf21012)
					short.Core = y.State.Core
					leaf.check(t, &short, v == r)
				}
				fmt.Println("boundary", name, num, r)
			}
			var u, v bls.Vector
			var t1, t2 int64
			if order%2 == 0 {
				u, t1 = full.prove(t, fullW, "node", id, leaf.vk)
			}
			v, t2 = leaf.prove(t, leafW, "budget", id, full.vk)
			if order%2 == 1 {
				u, t1 = full.prove(t, fullW, "node", id, leaf.vk)
			}
			if !slices.Equal(u, v) {
				t.Fatal("public mismatch")
			}
			fmt.Println("pair", name, id, t1, t2, radius, order%2)
			order++
		}
		// A different, well-formed anchor can be attested by the leaf alone.
		// Rebind authorization and issue a genuine proof for the outer splice test.
		x := stateAssignment210(t, 5)
		x.Start = stateAssignment210(t, 0).Start
		x.Core.Node.RoundState[0] = x.Start
		y, e := pack21011(policy2108(name, 5), retag2105(x, -1), capacity)
		must295(t, e)
		if capacity == 11 {
			full.check(t, &y, false)
		}
		short := variant21012(t, policy2108(name, 5), optimized, 5).(*leaf21012)
		short.Start = x.Start
		short.Core = y.State.Core
		leaf.prove(t, short, "node", 999, full.vk)
		if os.Getenv("ROUTE21018") == "1" {
			ref := variant21012(t, policy2108(name, 5), baseline, 5).(*leaf21012)
			ref.Start = x.Start
			ref.Core = y.State.Core
			full.prove(t, ref, "node", 998, leaf.vk)
			fmt.Println("alternate-bit", name)
		}
		fmt.Println("alternate", name)
		must295(t, os.Chdir(".."))
	}
}
