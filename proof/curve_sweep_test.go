//go:build zkfed_width64 && zkfed_rank5 && zkfed_packed_statement

package main

import (
	"fmt"
	"os"
	"testing"
	"time"

	"github.com/consensys/gnark/backend/groth16"
)

// Each bit specifies a cut after one of the first six rounds.
func cuts2103(mask int) ([]int, string) {
	var spans []int
	name := ""
	start := 0
	for i := 1; i <= 7; i++ {
		if i == 7 || mask&(1<<(i-1)) != 0 {
			spans = append(spans, i-start)
			name += fmt.Sprint(i - start)
			start = i
		}
	}
	return spans, name
}
func TestSweep2103(t *testing.T) {
	if os.Getenv("VERIFY2103") != "1" {
		t.Skip("offline")
	}
	keys := map[int]groth16.VerifyingKey{}
	packets := map[[2]int]packet2101{}
	for n := 1; n <= 7; n++ {
		key := groth16.NewVerifyingKey(outer292)
		must295(t, load(fmt.Sprintf("key%d.vk", n), key))
		keys[n] = key
		for off := 0; off+n <= 7; off++ {
			packets[[2]int{n, off}] = packetFrom2101(t, fmt.Sprintf("s%d_o%d_r0", n, off))
		}
	}
	anchor := packets[[2]int{7, 0}].header
	for trial := -1; trial < 5; trial++ {
		for j := 0; j < 64; j++ {
			spans, name := cuts2103((j + 17*(trial+1)) % 64)
			off := 0
			var chain []packet2101
			for _, n := range spans {
				chain = append(chain, packets[[2]int{n, off}])
				off += n
			}
			start := time.Now()
			err := verifyMixed2102(spans, chain, keys, anchor)
			elapsed := time.Since(start)
			must295(t, err)
			if trial >= 0 {
				fmt.Println("verify", name, trial, elapsed.Nanoseconds())
				continue
			}
			if verifyMixed2102(spans, chain[:len(chain)-1], keys, anchor) == nil {
				t.Fatal("truncation", name)
			}
			other := 1
			if spans[0] == 1 {
				other = 2
			}
			chain[0] = packets[[2]int{other, 0}]
			if verifyMixed2102(spans, chain, keys, anchor) == nil {
				t.Fatal("span substitution", name)
			}
			fmt.Println("controls", name)
		}
	}
}
