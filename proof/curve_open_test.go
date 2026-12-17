//go:build zkfed_width64 && zkfed_rank5 && zkfed_packed_statement

package main

import (
	"fmt"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
	"math/bits"
	"os"
	"testing"
)

// Only used as a leaf of window2101. The root must open the identical
// Start in every frame. No independent knowledge claim for the leaf.
type leaf21012 struct {
	Batch    bool `gnark:"-"`
	Core     compact296
	Start    frontend.Variable `gnark:",public"`
	Round    frontend.Variable `gnark:",public"`
	Original [2]frontend.Variable
	Factors  [4]aggregationOutputFactors
	Packed   aggregationOutputFactors
}

func (c *leaf21012) Define(api frontend.API) error {
	s := stateNode210{Core: c.Core, Start: c.Start, Round: c.Round, Original: c.Original}
	s.Core.Node.batchRange = c.Batch
	if len(s.Core.Links) != 1 {
		return fmt.Errorf("only group leaves allowed")
	}
	if len(c.Packed.A) > 0 {
		s.Core.Node.budget = &aggregationBudget{c.Packed, c.Original[0]}
	} else {
		n := native2106{Factors: c.Factors}
		if e := n.bind2106(api, &s); e != nil {
			return e
		}
	}
	return s.bind21012(api, false)
}
func leafOf21012(t *testing.T, policy string, s stateNode210, bucket bool) *leaf21012 {
	l := &leaf21012{Core: s.Core, Start: s.Start, Round: s.Round, Original: s.Original}
	l.Core.Node.Clients = nil
	if bucket {
		b, e := pack21011(policy, s, bucket21011(policy))
		must295(t, e)
		l.Packed = b.Packed
	} else {
		n, e := compact2106(policy, s)
		must295(t, e)
		l.Factors = n.Factors
	}
	return l
}
func variant21012(t *testing.T, policy, mode string, id int) frontend.Circuit {
	s := stateAssignment210(t, id)
	switch mode {
	case "full11", "root11":
		b, e := pack21011(policy, s, 11)
		must295(t, e)
		if mode == "full11" {
			return &b
		}
		return &leaf21012{Core: b.State.Core, Start: s.Start, Round: s.Round, Original: s.Original, Packed: b.Packed}
	case "native":
		n, e := compact2106(policy, s)
		must295(t, e)
		return &n
	case "bucket":
		b, e := pack21011(policy, s, bucket21011(policy))
		must295(t, e)
		return &b
	case "padded":
		return &hetero2105{State: s}
	case "batch":
		l := leafOf21012(t, policy, s, true)
		l.Batch = true
		return l
	case "leaf", "compact":
		return leafOf21012(t, policy, s, mode == "compact")
	default:
		t.Fatal(mode)
		return nil
	}
}
func TestShape21012(t *testing.T) {
	if os.Getenv("OPEN21012") != "1" {
		t.Skip("offline")
	}
	for _, name := range []string{"2222", "2444", "4444", "2458", "4488", "8888"} {
		must295(t, os.Chdir("2222"))
		modes := []string{"native", "leaf", "bucket", "compact", "padded"}
		if name == "2222" {
			modes = append(modes, "full11", "root11")
		}
		for _, mode := range modes {
			if (mode == "compact" || mode == "bucket") && name == "8888" || (mode == "bucket" || mode == "compact" || mode == "padded") && (name == "2444" || name == "4444" || name == "4488") {
				continue
			}
			fmt.Println("begin", name, mode)
			c := variant21012(t, name, mode, 0)
			cs, e := frontend.Compile(inner292.ScalarField(), r1cs.NewBuilder, c)
			must295(t, e)
			fmt.Println("shape", name, mode, cs.GetNbConstraints(), cs.GetNbSecretVariables(), cs.GetNbPublicVariables()-1, 1<<bits.Len(uint(cs.GetNbConstraints()+cs.GetNbPublicVariables()-1)))
		}
		must295(t, os.Chdir(".."))
	}
}
