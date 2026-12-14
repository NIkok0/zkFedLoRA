//go:build linux && (zkfed_width64 || zkfed_width128) && zkfed_sequence8 && zkfed_bridge_sponge && zkfed_pack_bridge_trace && zkfed_reuse_statement && zkfed_packed_statement && zkfed_rank4 && !zkfed_compact && !zkfed_layout && !zkfed_split9 && !zkfed_joint9

package main

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestWidthScale(t *testing.T) {
	if os.Getenv("SCALE_RUN") != "1" {
		t.Skip("opt-in setup")
	}
	must := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	base, err := linkedMatrixSystem()
	must(err)
	bp, err := newLinkedVerificationParameters(base)
	must(err)
	folded, err := compactParameters()
	must(err)
	var provers [2]groth16Prover
	var keys [2]groth16.VerifyingKey
	var setup [2]int64
	path := filepath.Join(t.TempDir(), "input.json")
	for trial := 0; trial <= 4; trial++ {
		tokens := make([]int, decoderTokens)
		for i := range tokens {
			tokens[i] = (i + trial) % decoderVocab
		}
		data, err := deriveDecoderFixture(tokens, demoBase(), demoInitialAdapter())
		must(err)
		// Public synthetic fixture only.
		data.Salt = strings.Repeat("00", 32)
		msg := encodeFixtureStep(make([]byte, contextSize), data, make([]byte, 32))
		raw, err := json.Marshal(data)
		must(err)
		must(os.WriteFile(path, raw, 0600))
		input, err := privateAssignment(msg, path)
		must(err)
		for pos := 0; pos < 2; pos++ {
			k := (pos + trial) % 2
			p := []linkedVerificationParameters{bp, folded}[k]
			if trial == 0 {
				circuit := []frontend.Circuit{&linkedCircuit{}, newCompactCircuit()}[k]
				cs, err := frontend.Compile(curve.ScalarField(), r1cs.NewBuilder, circuit)
				must(err)
				t.Log(inputWidth, k, cs.GetNbConstraints())
				if os.Getenv("SCALE_COMPILE_ONLY") == "1" {
					continue
				}
				start := time.Now()
				pk, vk, err := groth16.Setup(cs)
				must(err)
				setup[k] = time.Since(start).Milliseconds()
				provers[k] = groth16Prover{cs: cs, pk: pk}
				keys[k] = vk
			}
			m := measureProjection(t, msg, input, p, provers[k], keys[k], k == 1)
			if trial > 0 {
				cs := provers[k].cs
				fmt.Printf("FULL,%d,%d,%d,%d,%x,%d,%d,%d,%d,%d,%d,%d,%d,%d\n", inputWidth, trial, pos, k, sha256.Sum256(msg), cs.GetNbConstraints(), cs.GetNbPublicVariables()-1, setup[k], m.matrix, m.size, m.link, m.groth, m.total, m.verify)
			}
		}
		if os.Getenv("SCALE_COMPILE_ONLY") == "1" {
			return
		}
	}
}
