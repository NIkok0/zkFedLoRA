//go:build zkfed_width64 && zkfed_rank5 && zkfed_packed_statement

package main

import (
	"fmt"
	"os"
	"testing"
	"time"

	"github.com/consensys/gnark-crypto/ecc/bw6-761/fr"
	"github.com/consensys/gnark/backend/groth16"
)

// The verifier supplies the ordered spans and trusted keys. A packet cannot
// declare how many rounds it covers. Its span is bound by its circuit key.
func verifyMixed2102(layout []int, packets []packet2101, keys map[int]groth16.VerifyingKey, anchor [6]fr.Element) error {
	if len(layout) != len(packets) {
		return fmt.Errorf("length")
	}
	var acc fr.Element
	state := anchor[1]
	offset := 0
	var total uint64
	for i, n := range layout {
		vk, ok := keys[n]
		if !ok || n < 1 || n > 7-offset {
			return fmt.Errorf("span")
		}
		p := packets[i]
		h := p.header
		if h[0] != fr.NewElement(uint64(2+offset)) {
			return fmt.Errorf("round")
		}
		if h[1] != state {
			return fmt.Errorf("state")
		}
		if h[4] != acc {
			return fmt.Errorf("digest")
		}
		limit := cap2101(n)
		if n == 1 {
			limit = radius295
		}
		if !h[3].IsUint64() || h[3].Uint64() > uint64(limit) {
			return fmt.Errorf("radius")
		}
		if err := p.verify(vk); err != nil {
			return fmt.Errorf("proof: %w", err)
		}
		total += h[3].Uint64()
		state, acc = h[2], h[5]
		offset += n
	}
	if offset != 7 || total > uint64(cap2101(7)) {
		return fmt.Errorf("coverage")
	}
	if anchor != [6]fr.Element{fr.NewElement(2), anchor[1], state, fr.NewElement(total), {}, acc} {
		return fmt.Errorf("anchor")
	}
	return nil
}

func TestMixed2102(t *testing.T) {
	if os.Getenv("VERIFY2102") != "1" {
		t.Skip("offline")
	}
	keys := map[int]groth16.VerifyingKey{}
	for _, n := range []int{1, 2, 3, 4, 7} {
		k := groth16.NewVerifyingKey(outer292)
		must295(t, load(fmt.Sprintf("key%d.vk", n), k))
		keys[n] = k
	}
	anchor := packetFrom2101(t, "s7_o0_r0").header
	layouts := [][]int{{1, 1, 1, 1, 1, 1, 1}, {2, 2, 2, 1}, {4, 2, 1}, {4, 3}, {7}}
	names := []string{"1111111", "2221", "421", "43", "7"}
	chains := make([][][]packet2101, len(layouts))
	for i, layout := range layouts {
		for rep := 0; rep < 3; rep++ {
			var packets []packet2101
			off := 0
			for _, n := range layout {
				p := packetFrom2101(t, fmt.Sprintf("s%d_o%d_r%d", n, off, rep))
				packets = append(packets, p)
				off += n
			}
			must295(t, verifyMixed2102(layout, packets, keys, anchor))
			chains[i] = append(chains[i], packets)
			fmt.Println("verified", names[i], rep)
		}
	}
	// Rotate the first layout and balance three independent proof draws.
	for trial := 0; trial < 30; trial++ {
		for j := range layouts {
			i := (j + trial) % len(layouts)
			packets := chains[i][trial%3]
			start := time.Now()
			err := verifyMixed2102(layouts[i], packets, keys, anchor)
			elapsed := time.Since(start)
			must295(t, err)
			fmt.Println("verify", names[i], trial, elapsed.Nanoseconds())
		}
	}
	for i, layout := range layouts {
		ps := chains[i][0]
		reject := func(name string, plan []int, packets []packet2101, pin [6]fr.Element) {
			if verifyMixed2102(plan, packets, keys, pin) == nil {
				t.Fatal(names[i], name)
			}
			fmt.Println("rejected", names[i], name)
		}
		reject("truncate", layout, ps[:len(ps)-1], anchor)
		reject("extend", layout, append(append([]packet2101{}, ps...), ps[0]), anchor)
		bad := anchor
		bad[5] = fr.Element{}
		reject("anchor", layout, ps, bad)
		b := append([]packet2101{}, ps...)
		b[0].raw = append(append([]byte{}, b[0].raw...), 0)
		reject("trailing", layout, b, anchor)
		b[0] = ps[0]
		b[0].header[2] = fr.Element{}
		reject("tamper", layout, b, anchor)
		// Same starting round and incoming digest but a genuine proof of another span.
		b[0] = chains[0][0][0]
		if layout[0] == 1 {
			b[0] = chains[1][0][0]
		}
		reject("substitute", layout, b, anchor)
		if len(ps) > 1 {
			b[0] = ps[0]
			b[1] = ps[0]
			reject("repeat", layout, b, anchor)
			b[1] = ps[1]
			b[1].header[1] = fr.Element{}
			reject("state", layout, b, anchor)
			b[1] = ps[1]
			b[1].header[4] = fr.Element{}
			reject("digest", layout, b, anchor)
			b[1] = ps[1]
			b[1], b[0] = b[0], b[1]
			reject("swap", layout, b, anchor)
		}
	}
}
