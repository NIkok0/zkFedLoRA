//go:build zkfed_width64 && zkfed_sequence8 && zkfed_bridge_sponge && zkfed_pack_bridge_trace && zkfed_reuse_statement && zkfed_packed_statement && (zkfed_rank4 || zkfed_rank5 || zkfed_rank8)

package main

import (
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
	"zkfedlora/proof/opening"
)

func TestCompactReplay(t *testing.T) {
	root := os.Getenv("BUNDLE_ROOT")
	if root == "" {
		t.Skip("requires archived witnesses")
	}
	must := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	system, err := opening.NewFoldedLayout(opening.RankLayout{Tokens: batch, Width: bridgeWidth, Rank: openingRows, Blocks: []int{openingRows}})
	must(err)
	p, err := newLinkedVerificationParameters(system)
	must(err)
	base, err := frontend.Compile(curve.ScalarField(), r1cs.NewBuilder, &linkedCircuit{})
	must(err)
	compact, err := frontend.Compile(curve.ScalarField(), r1cs.NewBuilder, newCompactCircuit())
	must(err)
	fmt.Printf("compiled %d %d\n", base.GetNbConstraints(), compact.GetNbConstraints())
	if base.GetNbPublicVariables()-compact.GetNbPublicVariables() != 502 {
		t.Fatal("wrong public input count")
	}
	dir, chain, round := "mandatory", "dyn", 1
	if rank == 5 {
		round = 2
	}
	if rank == 8 {
		dir, chain, round = "p0/fixed8", "p0/fixed8/chains", 2
	}
	for trial := 0; trial <= 6; trial++ {
		i := max(0, trial-1)
		folder := fmt.Sprintf("v_proj/round-%d", round)
		which := fmt.Sprintf("client-%d/step-%d", 7+2*(i/2), i%2)
		s, err := readStatement(filepath.Join(root, chain, folder, "submissions", which, "statement.bin"))
		must(err)
		step, err := privateAssignment(s, filepath.Join(root, dir, "private", folder, which, "witness.json"))
		must(err)
		msg := s
		b, l, err := linkedWitness(msg, step, system)
		must(err)
		if !system.Verify(opening.MatrixStatement{Context: matrixStepContext(msg), TensorCommitments: b.Commitments[:]}, b.MatrixProof) {
			t.Fatal("fold invalid")
		}
		w, err := frontend.NewWitness(&l, curve.ScalarField())
		must(err)
		_, err = base.Solve(w)
		must(err)
		start := time.Now()
		rho, e, err := b.challenges(msg)
		must(err)
		if !b.verifyLink(p, rho, e) {
			t.Fatal("old link invalid")
		}
		old := time.Since(start)
		start = time.Now()
		wire, err := b.compactResponse(msg, p)
		must(err)
		elapsed := time.Since(start)
		if len(wire) != 804 {
			t.Fatal("unexpected wire size")
		}
		// Remove the original opening before calling the compact verifier.
		b.Response = [bridgeVectorSize]fr.Element{}
		b.BlindResponse = fr.Element{}
		start = time.Now()
		c, err := b.verifyCompact(msg, p, wire)
		must(err)
		verify := time.Since(start)
		c.Step, c.TraceSalt, c.MaskSalt, c.Mask = step, l.TraceSalt, l.MaskSalt, l.Mask
		c.DeltaY, c.DeltaX, c.RawGradA, c.RawGradB = l.DeltaY, l.DeltaX, l.RawGradA, l.RawGradB
		solve := func() error {
			witness, err := frontend.NewWitness(c, curve.ScalarField())
			must(err)
			_, err = compact.Solve(witness)
			return err
		}
		must(solve())
		if trial == 0 {
			continue
		}
		badY := append([]byte(nil), wire...)
		badY[31] ^= 1
		badIPA := append([]byte(nil), wire...)
		badIPA[len(wire)-1] ^= 1
		for _, bad := range [][]byte{badY, badIPA, wire[:len(wire)-1], append(append([]byte(nil), wire...), 0)} {
			if _, err := b.verifyCompact(msg, p, bad); err == nil {
				t.Fatal("bad proof accepted")
			}
		}
		if _, err := b.verifyCompact(append(msg, 0), p, wire); err == nil {
			t.Fatal("statement substitution")
		}
		b.Commitments[0], b.Commitments[1] = b.Commitments[1], b.Commitments[0]
		if _, err := b.verifyCompact(msg, p, wire); err == nil {
			t.Fatal("commitment swap")
		}
		v := c.Evaluation.(fr.Element)
		one := fr.One()
		v.Add(&v, &one)
		c.Evaluation = v
		if solve() == nil {
			t.Fatal("wrong circuit evaluation")
		}
		fmt.Printf("ROW,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d\n", rank, trial, len(b.MatrixProof), fr.Bytes*(bridgeVectorSize+1), len(wire), base.GetNbConstraints(), compact.GetNbConstraints(), base.GetNbPublicVariables()-1, compact.GetNbPublicVariables()-1, old.Microseconds(), elapsed.Microseconds(), verify.Microseconds())
	}
}
