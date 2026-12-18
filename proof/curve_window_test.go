//go:build zkfed_width64 && zkfed_rank5 && zkfed_packed_statement

package main

import (
	"fmt"
	"math/big"
	"math/bits"
	"os"
	"strconv"
	"testing"
	"time"

	bls "github.com/consensys/gnark-crypto/ecc/bls12-377/fr"
	"github.com/consensys/gnark-crypto/ecc/bw6-761/fr"
	native "github.com/consensys/gnark-crypto/ecc/bw6-761/fr/poseidon2"
	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
	sw "github.com/consensys/gnark/std/algebra/native/sw_bls12377"
	"github.com/consensys/gnark/std/commitments/pedersen"
	"github.com/consensys/gnark/std/hash/poseidon2"
	"github.com/consensys/gnark/std/math/emulated"
	rec "github.com/consensys/gnark/std/recursion/groth16"
	"zkfedlora/proof/internal/processmetrics"
)

const domain2101 = 0x5a464c32313031

type frame2101 struct {
	Rows           [5][width295]frontend.Variable
	Proofs         [5]rec.Proof[sw.G1Affine, sw.G2Affine]
	Starts, Rounds [5]frontend.Variable
	End            frontend.Variable
}

// Prefixes are fixed at compile time. The first four balance proving order
// (even/odd slots) and cover all three rounds, including the restart control.
func batch21014(count, round, slot int) bool {
	position := [3][4]int{{0, 3, 6, 9}, {1, 4, 7, 10}, {5, 2, 8, 11}}
	return position[round][slot] < count
}

func (c *window2101) batch(round, slot int) bool {
	if c.PerFrame != nil {
		return slot < c.PerFrame[round]
	}
	if c.Concentrated {
		return 4*round+slot < c.BatchCount
	}
	return batch21014(c.BatchCount, round, slot)
}

type window2101 struct {
	PerFrame     []int  `gnark:"-"`
	Concentrated bool   `gnark:"-"`
	ShareMSM     bool   `gnark:"-"`
	Hybrid       bool   `gnark:"-"`
	BatchCount   int    `gnark:"-"`
	BitKey       key295 `gnark:"-"`
	SharedTable  bool   `gnark:"-"`
	// Only P2.10.6 supplies a fixed menu and a single private selection.
	Menu         []key295 `gnark:"-"`
	Choice       []frontend.Variable
	Frames       []frame2101
	Key, RootKey key295 `gnark:"-"`
	// first round, start, end, radius sum, incoming and outgoing transcript
	Header [6]frontend.Variable `gnark:",public"`
}

func cap2101(n int) int { return n * radius295 / 2 }
func (c *window2101) Define(api frontend.API) error {
	h, err := poseidon2.New(api)
	if err != nil {
		return err
	}
	v, err := rec.NewVerifier[sw.ScalarField, sw.G1Affine, sw.G2Affine, sw.GT](api)
	if err != nil {
		return err
	}
	f, err := emulated.NewField[sw.ScalarField](api)
	if err != nil {
		return err
	}
	groupKey := c.Key
	if len(c.Menu) > 0 && len(c.Choice) != len(c.Frames) {
		if len(c.Choice) != 1 {
			return fmt.Errorf("missing policy selector")
		}
		groupKey, err = v.SwitchVerificationKey(c.Choice[0], c.Menu)
		if err != nil {
			return err
		}
	}
	var table table2106
	if c.SharedTable && len(c.Choice) != len(c.Frames) {
		if len(c.Menu) == 0 || len(groupKey.G1.K) != 6 || len(groupKey.CommitmentKeys) != 0 || len(groupKey.PublicAndCommitmentCommitted) != 0 {
			return fmt.Errorf("invalid selected key")
		}
		table = multiples2106(api, groupKey.G1.K[2])
	}
	prev, acc, total := c.Header[1], c.Header[4], frontend.Variable(0)
	for r, a := range c.Frames {
		if len(c.Menu) > 0 && len(c.Choice) == len(c.Frames) {
			groupKey, err = v.SwitchVerificationKey(c.Choice[r], c.Menu)
			if err != nil {
				return err
			}
			if c.SharedTable {
				if len(groupKey.G1.K) != 6 || len(groupKey.CommitmentKeys) != 0 || len(groupKey.PublicAndCommitmentCommitted) != 0 {
					return fmt.Errorf("invalid bucket key")
				}
				table = multiples2106(api, groupKey.G1.K[2])
			}
		}
		tree := tree295{Mode: "split", Key: groupKey, RootKey: c.RootKey}
		copy(tree.Rows[:], a.Rows[:])
		number := api.Add(c.Header[0], r)
		h.Reset()
		h.Write(domain2101, acc, number)
		sum := frontend.Variable(0)
		// A frame shares the start and round, with a distinct fixed base pair
		// for each leaf key. Root proofs retain their own complete MSM.
		var common [2]*emulated.Element[sw.ScalarField]
		var terms [2]*sw.G1Affine
		if c.ShareMSM {
			if !c.Hybrid || len(c.Menu) != 0 {
				return fmt.Errorf("expected static layout")
			}
			for j, val := range []frontend.Variable{prev, number} {
				common[j] = f.FromBits(api.ToBinary(val, inner292.ScalarField().BitLen())...)
				f.AssertIsInRange(common[j])
			}
		}
		for i, row := range a.Rows {
			api.AssertIsEqual(a.Starts[i], prev)
			api.AssertIsEqual(a.Rounds[i], number)
			sum = api.Add(sum, row[bound295])
			h.Write(row[auth295])
			inputs, key := tree.publicInputs(api, i)
			if c.Hybrid && i < 4 && !c.batch(r, i) {
				key = c.BitKey
			}
			if i == 4 {
				api.AssertIsEqual(row[base295], 0)
				api.AssertIsEqual(row[weight295], 4)
				inputs = append(inputs, a.End)
			} else {
				api.AssertIsEqual(row[base295], 4*i)
				api.AssertIsEqual(row[weight295], 1)
				api.AssertIsEqual(row[output295], a.Rows[4][first295+i])
			}
			inputs = append(inputs, a.Starts[i], a.Rounds[i])
			// Fixed bases use the existing fold. A selected base may share a constrained table.
			if i == 4 || len(c.Menu) == 0 {
				key, inputs, err = fold297(api, key, inputs)
				if err != nil {
					return err
				}
			} else if c.SharedTable {
				k := key.G1.K
				acc := table.add(api, k[0], inputs[1])
				key.G1.K = append([]sw.G1Affine{acc, k[1]}, k[3:]...)
				inputs = append([]frontend.Variable{inputs[0]}, inputs[2:]...)
			}
			if c.ShareMSM && i < 4 {
				// After metadata folding, the order is ONE, auth, output,
				// start, round and optionally the private commitment scalar.
				k := key.G1.K
				idx := len(key.CommitmentKeys)
				if len(inputs) != 4 || len(k) != 5+idx || idx > 1 || (idx == 1) != c.batch(r, i) {
					return fmt.Errorf("unexpected frame key")
				}
				if terms[idx] == nil {
					curve, err := sw.NewCurve(api)
					if err != nil {
						return err
					}
					terms[idx], err = curve.MultiScalarMul([]*sw.G1Affine{&k[3], &k[4]}, common[:])
					if err != nil {
						return err
					}
				}
				offset := k[0]
				offset.AddUnified(api, *terms[idx])
				key.G1.K = append([]sw.G1Affine{offset, k[1], k[2]}, k[5:]...)
				inputs = inputs[:2]
			}
			w := rec.Witness[sw.ScalarField]{Public: make([]emulated.Element[sw.ScalarField], len(inputs))}
			for j, val := range inputs {
				if c.ShareMSM && i == 4 && j >= len(inputs)-2 {
					w.Public[j] = *common[j-(len(inputs)-2)]
					continue
				}
				x := f.FromBits(api.ToBinary(val, inner292.ScalarField().BitLen())...)
				f.AssertIsInRange(x)
				w.Public[j] = *x
			}
			if err = v.AssertProof(key, a.Proofs[i], w, rec.WithSubgroupCheck()); err != nil {
				return err
			}
		}
		api.ToBinary(api.Sub(radius295, sum), 28)
		total = api.Add(total, sum)
		prev = a.End
		acc = h.Sum()
	}
	if len(c.Frames) > 1 {
		api.ToBinary(api.Sub(cap2101(len(c.Frames)), total), 32)
	}
	api.AssertIsEqual(prev, c.Header[2])
	api.AssertIsEqual(total, c.Header[3])
	api.AssertIsEqual(acc, c.Header[5])
	return nil
}
func frameFrom2101(t *testing.T, index int) frame2101 {
	a := transition210{Tree: tree295{Mode: "split"}}
	for i := 0; i < 5; i++ {
		id := 5*index + i
		if index >= 2 {
			id += 9
		}
		if index == -1 {
			id = 13 + i
		}
		if index == -2 {
			id = i
			if i == 4 {
				id = 18
			}
		}
		a.put(t, i, id)
		src := stateAssignment210(t, id)
		check := func(x frontend.Variable, y frontend.Variable) {
			e := y.(bls.Element)
			if e.BigInt(new(big.Int)).Cmp(x.(*big.Int)) != 0 {
				t.Fatal("anchor mismatch", id)
			}
		}
		check(a.Tree.Rows[i][auth295], src.Core.Node.Authorization)
		check(a.Starts[i], src.Start)
		if a.Tree.Rows[i][bound295].(uint64) != src.Core.Meta.(uint64)&((1<<28)-1) || a.Rounds[i].(*big.Int).Uint64() != src.Round.(uint64) {
			t.Fatal("metadata", id)
		}
		if i == 4 {
			check(a.Ends[0], src.Core.Output)
		}
	}
	var b frame2101
	copy(b.Rows[:], a.Tree.Rows[:])
	copy(b.Proofs[:], a.Tree.Proofs[:])
	copy(b.Starts[:], a.Starts[:])
	copy(b.Rounds[:], a.Rounds[:])
	b.End = a.Ends[0]
	return b
}
func as2101(v frontend.Variable) fr.Element { var e fr.Element; e.SetBigInt(v.(*big.Int)); return e }
func (a *window2101) bind(seed fr.Element) {
	acc := seed
	var sum uint64
	for _, b := range a.Frames {
		h := native.NewHasher()
		h.WriteElements(fr.NewElement(domain2101), acc, as2101(b.Rounds[0]))
		for _, row := range b.Rows {
			sum += row[bound295].(uint64)
			h.WriteElements(as2101(row[auth295]))
		}
		acc = h.SumDigest()
	}
	a.Header = [6]frontend.Variable{as2101(a.Frames[0].Rounds[0]), as2101(a.Frames[0].Starts[0]), as2101(a.Frames[len(a.Frames)-1].End), fr.NewElement(sum), seed, acc}
}
func TestWindow2101(t *testing.T) {
	if os.Getenv("INTERLEAVE21015") != "1" {
		runWindow2101(t, "public", nil)
		return
	}
	if os.Getenv("SPAN") != "3" || os.Getenv("OUTER2105") != "1" || os.Getenv("RANGE21013") != "1" || len(cases2105) != 4 {
		t.Fatal("invalid panel")
	}
	arms := map[string]func(int, int){}
	route := os.Getenv("ROUTE21018") == "1"
	names := []string{"full", "hybrid", "shared"}
	if route {
		names = []string{"full", "hybrid", "spread", "shared"}
	}
	for _, mode := range names {
		fmt.Println("arm", mode)
		t.Setenv("SHARED2107", "1")
		t.Setenv("MASK21014", "")
		if mode == "full" {
			t.Setenv("SHARED2107", "0")
		}
		if mode == "hybrid" {
			t.Setenv("MASK21014", "4")
		}
		if route {
			t.Setenv("SHARED2107", "1")
			t.Setenv("MSM21017", "1")
			t.Setenv("MASK21014", map[string]string{"full": "0", "hybrid": "8", "spread": "8", "shared": "12"}[mode])
			t.Setenv("PACK21018", strconv.FormatBool(mode == "hybrid"))
		}
		runWindow2101(t, mode+"/public", func(f func(int, int)) { arms[mode] = f })
	}
	plan, e := os.Open("schedule.txt")
	must295(t, e)
	defer plan.Close()
	for block := 0; block < 12; block++ {
		var i, rep int
		modes := make([]string, len(names))
		_, e = fmt.Fscan(plan, &i, &rep)
		must295(t, e)
		for j := range modes {
			_, e = fmt.Fscan(plan, &modes[j])
			must295(t, e)
		}
		must295(t, e)
		if i < 0 || i >= 4 || rep < 0 || rep >= 3 {
			t.Fatal("invalid draw")
		}
		seen := map[string]bool{}
		for _, mode := range modes {
			if seen[mode] || arms[mode] == nil {
				t.Fatal("invalid arm")
			}
			seen[mode] = true
			fmt.Println("arm", mode)
			arms[mode](i, rep)
		}
	}
}

// Retain compiled circuits and keys together so no setup or reload falls
// between timed draws. The ordinary standalone path still proves immediately.
func runWindow2101(t *testing.T, dir string, register func(func(int, int))) {
	if os.Getenv("SPAN") == "" {
		t.Skip("offline")
	}
	n, e := strconv.Atoi(os.Getenv("SPAN"))
	must295(t, e)
	hetero := os.Getenv("OUTER2105") == "1"
	matched := os.Getenv("MATCH2104") == "1" || hetero
	if matched && n != 3 {
		t.Fatal("matched span")
	}
	mixed := os.Getenv("MIX2102") == "1" || matched
	sweep := os.Getenv("SWEEP2103") == "1"
	if sweep && (n < 1 || n > 7) {
		t.Fatal("sweep span")
	}
	if !sweep && n != 1 && !(mixed && n == 3) && n != 2 && n != 4 && n != 7 {
		t.Fatal("span")
	}
	fixed := func(path string) key295 {
		k := groth16.NewVerifyingKey(inner292)
		must295(t, load(path, k))
		vk, e := rec.ValueOfVerifyingKeyFixed[sw.G1Affine, sw.G2Affine, sw.GT](k)
		must295(t, e)
		return vk
	}
	shared := os.Getenv("SHARED2107") == "1"
	groupPath := "key1.vk"
	if shared {
		if !hetero || os.Getenv("BUDGET2107") != "1" || os.Getenv("MENU2106") == "1" {
			t.Fatal("invalid shared mode")
		}
		groupPath = "budget.vk"
	}
	a := window2101{Key: fixed(groupPath), RootKey: fixed("key5.vk"), Frames: make([]frame2101, n)}
	sweepMask := os.Getenv("SWEEP21014") == "1"
	if raw := os.Getenv("MASK21014"); raw != "" {
		count, err := strconv.Atoi(raw)
		if err != nil || count < 0 || count > 12 || !shared || n != 3 || os.Getenv("RANGE21013") != "1" || (!sweepMask && count < 2 && !(count == 0 && os.Getenv("ROUTE21018") == "1")) {
			t.Fatal("invalid batch count")
		}
		a.Hybrid, a.BatchCount, a.BitKey = true, count, fixed("key1.vk")
		a.Concentrated = os.Getenv("PACK21018") == "true"
		if a.Concentrated && count != 8 {
			t.Fatal("expected eight packed slots")
		}
		fmt.Println("batch-count", count)
	} else if sweepMask {
		t.Fatal("missing mask")
	}
	if os.Getenv("MSM21017") == "1" {
		if !a.Hybrid {
			t.Fatal("static mask required")
		}
		a.ShareMSM = true
		fmt.Println("shared-msm", a.BatchCount)
	}
	if shared && os.Getenv("RANGE21013") == "1" {
		if len(a.Key.CommitmentKeys) != 1 {
			t.Fatal("expected one range commitment")
		}
		for r := range a.Frames {
			for j := 0; j < 4; j++ {
				if a.Hybrid && !a.batch(r, j) {
					continue
				}
				fmt.Println("batch-slot", r, j)
				a.Frames[r].Proofs[j].Commitments = make([]pedersen.Commitment[sw.G1Affine], 1)
			}
		}
	}
	bucket := os.Getenv("BUCKET21011") == "1"
	if bucket {
		if n != 3 || !hetero || os.Getenv("VARIABLE21011") != "1" || shared || os.Getenv("MENU2106") == "1" {
			t.Fatal("invalid bucket mode")
		}
		a.Menu = []key295{fixed("cap16.vk"), fixed("cap24.vk"), fixed("key1.vk")}
		a.Choice = make([]frontend.Variable, n)
		a.SharedTable = true
	}
	special := os.Getenv("MENU2106") == "1"
	if special {
		if !hetero {
			t.Fatal("menu requires panels")
		}
		a.SharedTable = os.Getenv("TABLE2106") == "1"
		a.Choice = make([]frontend.Variable, 1)
		for _, name := range cases2105 {
			a.Menu = append(a.Menu, fixed(name+"/native.vk"))
		}
	}
	field := outer292.ScalarField()
	start := time.Now()
	mark := func(label string) {
		elapsed := time.Since(start)
		rss, _ := processmetrics.PeakRSSKiB()
		fmt.Println(label, elapsed.Nanoseconds(), rss)
		start = time.Now()
	}
	cs, e := frontend.Compile(field, r1cs.NewBuilder, &a)
	must295(t, e)
	mark("compile")
	if cs.GetNbPublicVariables() != 7 {
		t.Fatal("arity")
	}
	fmt.Println("shape", n, cs.GetNbConstraints(), 1<<bits.Len(uint(cs.GetNbConstraints()+6)))
	if sweepMask {
		return
	}
	var panels []window2101
	if hetero {
		for _, name := range cases2105 {
			must295(t, os.Chdir(name))
			panel := a
			panel.Frames = make([]frame2101, n)
			for j := range panel.Frames {
				panel.Frames[j] = frameFrom2101(t, j)
			}
			if special || shared || bucket {
				prefix := "budget"
				if bucket {
					prefix = "bucket"
					panel.Choice = make([]frontend.Variable, n)
				}
				if special {
					prefix = "native"
					panel.Choice = []frontend.Variable{len(panels)}
				}
				for j := range panel.Frames {
					if bucket {
						id := j * 5
						if id >= 10 {
							id += 9
						}
						cap := bucket21011(policy2108(name, id))
						panel.Choice[j] = cap/8 - 2
						if cap == 32 {
							continue
						}
					}
					for slot := 0; slot < 4; slot++ {
						if a.Hybrid && !a.batch(j, slot) {
							continue
						}
						id := j*5 + slot
						if id >= 10 {
							id += 9
						}
						raw, err := os.ReadFile(fmt.Sprintf("%s%d.proof", prefix, id))
						must295(t, err)
						proof, err := read292(inner292, raw)
						must295(t, err)
						panel.Frames[j].Proofs[slot], err = rec.ValueOfProof[sw.G1Affine, sw.G2Affine](proof)
						must295(t, err)
					}
				}
			}
			panel.bind(fr.Element{})
			panels = append(panels, panel)
			must295(t, os.Chdir(".."))
		}
	} else {
		for i := range a.Frames {
			a.Frames[i] = frameFrom2101(t, i)
		}
		a.bind(fr.Element{})
	}
	solve := func(b window2101, name string) {
		b.bind(fr.Element{})
		w, e := frontend.NewWitness(&b, field)
		must295(t, e)
		if (cs.IsSolved(w) == nil) != (name == "honest") {
			t.Fatal(name)
		}
		fmt.Println("checked", name)
	}
	if hetero {
		for i, p := range panels {
			solve(p, "honest")
			if bucket {
				wrong := p
				wrong.Choice = append([]frontend.Variable(nil), p.Choice...)
				wrong.Choice[1] = (p.Choice[1].(int) + 1) % 3
				solve(wrong, "wrong-key")
				wrong.Choice[1] = 3
				solve(wrong, "out-of-range")
			}
			if special {
				wrong := p
				wrong.Choice = []frontend.Variable{(i + 1) % len(panels)}
				solve(wrong, "wrong-key")
				wrong.Choice = []frontend.Variable{len(panels)}
				solve(wrong, "out-of-range")
			}
			if shared && os.Getenv("OPEN21012") == "1" {
				must295(t, os.Chdir(cases2105[i]))
				alt := transition210{Tree: tree295{Mode: "split"}}
				bitOnly := a.Hybrid && a.BatchCount == 0
				if bitOnly {
					alt.put(t, 0, 998)
				} else {
					alt.put(t, 0, 999)
				}
				must295(t, os.Chdir(".."))
				changed := p
				changed.Frames = append([]frame2101(nil), p.Frames...)
				changed.Frames[1].Starts[0] = alt.Starts[0]
				changed.Frames[1].Rows[0] = alt.Tree.Rows[0]
				changed.Frames[1].Proofs[0] = alt.Tree.Proofs[0]
				solve(changed, "alternate-start")
				if os.Getenv("RANGE21013") == "1" {
					if !bitOnly {
						tampered := p
						tampered.Frames = append([]frame2101(nil), p.Frames...)
						tampered.Frames[1].Proofs[0].CommitmentPok = p.Frames[0].Proofs[0].CommitmentPok
						solve(tampered, "wrong-opening")
					}
					if a.ShareMSM {
						for _, slot := range []int{0, 3} {
							changed := p
							changed.Frames = append([]frame2101(nil), p.Frames...)
							changed.Frames[1].Rounds[slot] = p.Frames[0].Rounds[slot]
							solve(changed, fmt.Sprintf("wrong-round-%d", slot))
							changed.Frames[1] = p.Frames[1]
							changed.Frames[1].Starts[slot] = p.Frames[0].Starts[slot]
							solve(changed, fmt.Sprintf("wrong-start-%d", slot))
						}
					}
				}
			}
			bad := p
			bad.Frames = append([]frame2101(nil), p.Frames...)
			if os.Getenv("DYNAMIC2108") == "1" || os.Getenv("VARIABLE21011") == "1" {
				// Equal schedule prefixes can have identical handoffs. Substitute
				// only a proof, keeping the original authenticated row unchanged.
				bad.Frames[1].Proofs[0] = panels[(i+1)%len(panels)].Frames[1].Proofs[0]
			} else {
				bad.Frames[1] = panels[(i+1)%len(panels)].Frames[1]
			}
			solve(bad, "cross-panel")
		}
	} else {
		solve(a, "honest")
	}
	if n > 1 && !hetero {
		b := a
		b.Frames = append([]frame2101(nil), a.Frames...)
		b.Frames[1] = frameFrom2101(t, -1)
		solve(b, "rollback")
		b.Frames[1] = a.Frames[0]
		solve(b, "repeat")
		b.Frames[1] = frameFrom2101(t, 2)
		solve(b, "skip")
		if n == 2 {
			b.Frames[1] = a.Frames[1]
			b.Frames[0] = frameFrom2101(t, -2)
			solve(b, "budget")
		}
	}
	start = time.Now()
	pk, vk, e := groth16.Setup(cs)
	must295(t, e)
	mark("setup")
	must295(t, save(fmt.Sprintf("%s/key%d.vk", dir, n), vk))
	prove := func(name string) {
		w, e := frontend.NewWitness(&a, field)
		must295(t, e)
		pub, e := w.Public()
		must295(t, e)
		start = time.Now()
		p, e := groth16.Prove(cs, pk, w)
		must295(t, e)
		mark("prove " + name)
		must295(t, groth16.Verify(p, vk, pub))
		must295(t, save(dir+"/"+name+".proof", p))
		var raw []byte
		for i, x := range pub.Vector().(fr.Vector) {
			if x != a.Header[i].(fr.Element) {
				t.Fatal("order")
			}
			v := x.Bytes()
			raw = append(raw, v[:]...)
		}
		must295(t, os.WriteFile(dir+"/"+name+".bin", raw, 0600))
	}
	if register != nil {
		register(func(i, rep int) {
			a = panels[i]
			prove(fmt.Sprintf("%s_%d", cases2105[i], rep))
		})
		return
	}
	if hetero {
		for rep := 0; rep < 3; rep++ {
			for j := range panels {
				i := (j + rep) % len(panels)
				a = panels[i]
				prove(fmt.Sprintf("%s_%d", cases2105[i], rep))
			}
		}
		return
	}
	if matched {
		for i := 0; i < 3; i++ {
			prove(fmt.Sprintf("rep%d", i))
		}
		return
	}
	if mixed || sweep {
		// Reconstruct the incoming transcript from the same checked assignments.
		all := make([]frame2101, 7)
		for i := range all {
			all[i] = frameFrom2101(t, i)
		}
		starts := map[int][]int{1: {0, 1, 2, 3, 4, 5, 6}, 2: {0, 2, 4}, 3: {4}, 4: {0}, 7: {0}}[n]
		reps := 3
		if sweep {
			starts = make([]int, 8-n)
			for i := range starts {
				starts[i] = i
			}
			reps = 1
		}
		for rep := 0; rep < reps; rep++ {
			for j := range starts {
				off := starts[(j+rep)%len(starts)]
				var seed fr.Element
				if off > 0 {
					prefix := window2101{Frames: all[:off]}
					prefix.bind(seed)
					seed = prefix.Header[5].(fr.Element)
				}
				a.Frames = all[off : off+n]
				a.bind(seed)
				prove(fmt.Sprintf("s%d_o%d_r%d", n, off, rep))
			}
		}
		return
	}
	if n > 1 {
		prove(fmt.Sprintf("mono%d", n))
		return
	}
	var seed fr.Element
	for i := 0; i < 7; i++ {
		if i == 1 {
			a.Frames[0] = frameFrom2101(t, -1)
			a.bind(seed)
			prove("rollback")
		}
		a.Frames[0] = frameFrom2101(t, i)
		a.bind(seed)
		prove(fmt.Sprintf("w%d", i))
		seed = a.Header[5].(fr.Element)
	}
}
