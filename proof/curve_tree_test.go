//go:build zkfed_width64 && zkfed_rank5 && zkfed_packed_statement

package main

import (
	"fmt"
	"math/big"
	"os"
	"strconv"
	"testing"
	"time"
	"zkfedlora/proof/internal/recursion"

	bls "github.com/consensys/gnark-crypto/ecc/bls12-377/fr"
	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
	sw "github.com/consensys/gnark/std/algebra/native/sw_bls12377"
	"github.com/consensys/gnark/std/hash/poseidon2"
	"github.com/consensys/gnark/std/math/emulated"
	rec "github.com/consensys/gnark/std/recursion/groth16"
	"zkfedlora/proof/internal/processmetrics"
)

type key295 = recursion.Key

type tree295 struct {
	Fold    bool              `gnark:"-"`
	Pad     int               `gnark:"-"`
	Mode    string            `gnark:"-"`
	RootKey key295            `gnark:"-"`
	Root    frontend.Variable `gnark:",public"`
	Rows    [10][width295]frontend.Variable
	Proofs  [10]rec.Proof[sw.G1Affine, sw.G2Affine]
	Key     key295 `gnark:"-"`
	Ablate  bool   `gnark:"-"`
}

func (c *tree295) Define(api frontend.API) error {
	return c.defineTree(api, nil)
}

func (c *tree295) defineTree(api frontend.API, extra func(int) []frontend.Variable) error {
	h, err := poseidon2.New(api)
	if err != nil {
		return err
	}
	h.Write(domain294(), len(c.Rows))
	v, err := rec.NewVerifier[sw.ScalarField, sw.G1Affine, sw.G2Affine, sw.GT](api)
	if err != nil {
		return err
	}
	f, err := emulated.NewField[sw.ScalarField](api)
	if err != nil {
		return err
	}
	for i, row := range c.Rows {
		h.Write(api.Add(slot294(i), row[auth295]))
		inputs, key := c.publicInputs(api, i)
		if extra != nil {
			inputs = append(inputs, extra(i)...)
		}
		if c.Fold {
			if c.Mode != "split" {
				return fmt.Errorf("folding requires split nodes")
			}
			key, inputs, err = recursion.FoldMetadata(api, key, inputs)
			if err != nil {
				return err
			}
		}
		w := rec.Witness[sw.ScalarField]{Public: make([]emulated.Element[sw.ScalarField], len(inputs))}
		for j, val := range inputs {
			x := f.FromBits(api.ToBinary(val, inner292.ScalarField().BitLen())...)
			f.AssertIsInRange(x)
			w.Public[j] = *x
		}
		if err := v.AssertProof(key, c.Proofs[i], w, rec.WithSubgroupCheck()); err != nil {
			return err
		}
	}
	computed := h.Sum()
	api.AssertIsEqual(computed, c.Root)
	// Repeat an existing constraint only in the FFT boundary controls.
	for i := 0; i < c.Pad; i++ {
		api.AssertIsEqual(computed, c.Root)
	}
	if c.Ablate {
		return nil
	}
	for start := 0; start < len(c.Rows); start += 5 {
		root := c.Rows[start+4]
		api.AssertIsEqual(root[base295], 0)
		api.AssertIsEqual(root[weight295], 4)
		total := root[bound295]
		for j := 0; j < 4; j++ {
			group := c.Rows[start+j]
			api.AssertIsEqual(group[base295], 4*j)
			api.AssertIsEqual(group[weight295], 1)
			api.AssertIsEqual(group[output295], root[first295+j])
			total = api.Add(total, group[bound295])
		}
		// Each verified inner radius is 28 bits. The sum cannot wrap in BW6.
		api.ToBinary(api.Sub(radius295, total), 28)
	}
	return nil
}

func (a *tree295) rehash() {
	auth := make([]frontend.Variable, len(a.Rows))
	for i, row := range a.Rows {
		auth[i] = row[auth295]
	}
	a.Root = root294(auth)
}

func (a *tree295) readNode(t *testing.T, slot, id int) {
	t.Helper()
	var vec bls.Vector
	must295(t, load(fmt.Sprintf("node%d.pub", id), &vec))
	if a.Mode != "" {
		a.expand296(t, slot, vec)
	} else if len(vec) != width295 {
		t.Fatal("width")
	} else {
		for j := range vec {
			a.Rows[slot][j] = vec[j].BigInt(new(big.Int))
		}
	}
	raw, err := os.ReadFile(fmt.Sprintf("node%d.proof", id))
	must295(t, err)
	p, err := read292(inner292, raw)
	must295(t, err)
	a.Proofs[slot], err = rec.ValueOfProof[sw.G1Affine, sw.G2Affine](p)
	must295(t, err)
}

func TestTree295(t *testing.T) {
	if os.Getenv("LINK295") != "outer" {
		t.Skip("offline")
	}
	fixed := func(path string) key295 {
		key := groth16.NewVerifyingKey(inner292)
		must295(t, load(path, key))
		vk, err := rec.ValueOfVerifyingKeyFixed[sw.G1Affine, sw.G2Affine, sw.GT](key)
		must295(t, err)
		return vk
	}
	shape := tree295{Mode: os.Getenv("COMPACT296")}
	switch shape.Mode {
	case "":
		shape.Key = fixed("link.vk")
	case "packed":
		shape.Key = fixed("key5.vk")
	case "split":
		shape.Key = fixed("key1.vk")
		shape.RootKey = fixed("key4.vk")
	default:
		t.Fatal("unknown shape")
	}
	if value := os.Getenv("FFT297"); value != "" {
		pad, e := strconv.Atoi(value)
		must295(t, e)
		if pad < 0 || pad > 20000 {
			t.Fatal("padding out of range")
		}
		shape.Fold = true
		shape.Pad = pad
	}
	a := shape
	expected := make([]frontend.Variable, len(a.Rows))
	for i := range a.Rows {
		a.readNode(t, i, i)
		z := assignment377(t, i).Authorization.(bls.Element)
		expected[i] = z.BigInt(new(big.Int))
	}
	a.rehash()
	anchor := root294(expected)
	if a.Root != anchor {
		t.Fatal("anchor mismatch")
	}
	raw := anchor.Bytes()
	must295(t, os.WriteFile("root.bin", raw[:], 0600))
	field := outer292.ScalarField()
	start := time.Now()
	mark := func(stage string) {
		elapsed := time.Since(start)
		rss, _ := processmetrics.PeakRSSKiB()
		fmt.Println(stage, elapsed, "peakKiB", rss)
		start = time.Now()
	}
	for _, ablate := range []bool{true, false} {
		start = time.Now()
		shape.Ablate = ablate
		cs, err := frontend.Compile(field, r1cs.NewBuilder, &shape)
		must295(t, err)
		fmt.Println("ablate", ablate, "constraints", cs.GetNbConstraints(), "public", cs.GetNbPublicVariables()-1)
		mark("compile")
		full, err := frontend.NewWitness(&a, field)
		must295(t, err)
		must295(t, cs.IsSolved(full))
		mark("solve")
		for _, test := range []struct {
			name     string
			slot, id int
		}{
			{"disconnect", 4, 10}, {"wrong-weight", 4, 11}, {"over-budget", 4, 12}, {"duplicate", 0, 1}, {"cross-round", 0, 5},
		} {
			b := a
			b.readNode(t, test.slot, test.id)
			b.rehash()
			if b.Root == a.Root {
				t.Fatal("unchanged test", test.name)
			}
			invalid, err := frontend.NewWitness(&b, field)
			must295(t, err)
			err = cs.IsSolved(invalid)
			if ablate {
				must295(t, err)
			} else if err == nil {
				t.Fatal("accepted", test.name)
			}
			fmt.Println(test.name, "recomputed-root accepted", err == nil)
		}
		if ablate && os.Getenv("FFT297_REPEAT") == "5" {
			// Without tree rules, the proof itself must bind every metadata bit.
			for _, i := range []int{0, 4} {
				for _, j := range []int{bound295, weight295, base295} {
					b := a
					b.Rows[i][j] = a.Rows[i][j].(uint64) ^ 1
					bad, e := frontend.NewWitness(&b, field)
					must295(t, e)
					if cs.IsSolved(bad) == nil {
						t.Fatal("accepted metadata mutation", i, j)
					}
				}
			}
			fmt.Println("rejected six metadata mutations")
		}
		mark("controls")
		if ablate {
			continue
		}
		if want := os.Getenv("FFT297_EXPECT"); want != "" {
			count, e := strconv.Atoi(want)
			must295(t, e)
			if count != cs.GetNbConstraints() {
				t.Fatal("unexpected constraint count")
			}
		}
		pk, out, err := groth16.Setup(cs)
		must295(t, err)
		mark("setup")
		must295(t, save("digest.vk", out))
		pub, err := full.Public()
		must295(t, err)
		reps := 3
		if os.Getenv("FFT297_REPEAT") == "5" {
			reps = 5
		}
		for i := 0; i < reps; i++ {
			start = time.Now()
			p, err := groth16.Prove(cs, pk, full)
			must295(t, err)
			mark("prove")
			must295(t, groth16.Verify(p, out, pub))
			if i == 0 {
				must295(t, save("digest.proof", p))
			}
		}
	}
}
