//go:build zkfed_width64 && zkfed_sequence8 && zkfed_bridge_sponge && zkfed_pack_bridge_trace && zkfed_reuse_statement && zkfed_packed_statement && zkfed_rank4

package main

import (
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
	"zkfedlora/proof/opening"
)

func TestCompactGroth16(t *testing.T) {
	root := os.Getenv("COMPACT_FULL_ROOT")
	if root == "" {
		t.Skip("opt-in full projection")
	}
	must := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	statement, err := readStatement(filepath.Join(root, "dyn/v_proj/round-1/submissions/client-7/step-0/statement.bin"))
	must(err)
	step, err := privateAssignment(statement, filepath.Join(root, "mandatory/private/v_proj/round-1/client-7/step-0/witness.json"))
	must(err)
	system, err := opening.NewFoldedLayout(opening.RankLayout{Tokens: batch, Width: bridgeWidth, Rank: openingRows, Blocks: []int{openingRows}})
	must(err)
	params, err := newLinkedVerificationParameters(system)
	must(err)
	b, l, err := linkedWitness(statement, step, system)
	must(err)
	response, err := b.compactResponse(statement, params)
	must(err)
	c, err := b.verifyCompact(statement, params, response)
	must(err)
	c.Step, c.TraceSalt, c.MaskSalt, c.Mask = step, l.TraceSalt, l.MaskSalt, l.Mask
	c.DeltaY, c.DeltaX, c.RawGradA, c.RawGradB = l.DeltaY, l.DeltaX, l.RawGradA, l.RawGradB
	cs, err := frontend.Compile(curve.ScalarField(), r1cs.NewBuilder, newCompactCircuit())
	must(err)
	w, err := frontend.NewWitness(c, curve.ScalarField())
	must(err)
	_, err = cs.Solve(w)
	must(err)
	fmt.Println("starting setup")
	start := time.Now()
	pk, vk, err := groth16.Setup(cs)
	must(err)
	setup := time.Since(start)
	fmt.Println("starting proof")
	start = time.Now()
	proof, err := groth16.Prove(cs, pk, w)
	must(err)
	elapsed := time.Since(start)
	var buf bytes.Buffer
	_, err = proof.WriteTo(&buf)
	must(err)
	b.ArithmeticProof = buf.Bytes()
	raw, err := b.encodeCompact(response)
	must(err)
	start = time.Now()
	must(checkCompactProjection(vk, statement, raw, params))
	verified := time.Since(start)
	if _, err := decodeLinked(raw); err == nil {
		t.Fatal("legacy accepted compact")
	}
	if _, _, err := decodeCompact(b.encode()); err == nil {
		t.Fatal("compact accepted legacy")
	}
	for _, i := range []int{0, responseOffset, responseOffset + 32, responseOffset + len(response) + 8, len(raw) - 1} {
		bad := append([]byte(nil), raw...)
		bad[i] ^= 1
		if checkCompactProjection(vk, statement, bad, params) == nil {
			t.Fatal("accepted modified bundle", i)
		}
	}
	fmt.Printf("FULL,%d,%d,%d,%d,%d,%d,%d,%d\n", rank, len(b.MatrixProof), len(response), buf.Len(), len(raw), setup.Milliseconds(), elapsed.Milliseconds(), verified.Microseconds())
}
