//go:build zkfed_width64 && zkfed_rank5 && zkfed_packed_statement

package main

import (
	"fmt"
	"os"
	"testing"
	"time"

	"github.com/consensys/gnark-crypto/ecc/bw6-761/fr"
	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/frontend"
)

type packet2101 struct {
	header [6]fr.Element
	raw    []byte
}

func packetFrom2101(t *testing.T, name string) packet2101 {
	var p packet2101
	b, e := os.ReadFile(name + ".bin")
	must295(t, e)
	if len(b) != 6*fr.Bytes {
		t.Fatal("header length")
	}
	for i := range p.header {
		must295(t, p.header[i].SetBytesCanonical(b[i*fr.Bytes:(i+1)*fr.Bytes]))
	}
	p.raw, e = os.ReadFile(name + ".proof")
	must295(t, e)
	return p
}
func (p packet2101) verify(vk groth16.VerifyingKey) error {
	proof, e := read292(outer292, p.raw)
	if e != nil {
		return e
	}
	var a window2101
	for i, x := range p.header {
		a.Header[i] = x
	}
	w, e := frontend.NewWitness(&a, outer292.ScalarField(), frontend.PublicOnly())
	if e != nil {
		return e
	}
	return groth16.Verify(proof, vk, w)
}

// The caller pins the keys, span and expected header independently of the packets.
func join2101(n int, anchor [6]fr.Element, ps []packet2101, vk groth16.VerifyingKey) error {
	if len(ps) != n {
		return fmt.Errorf("length")
	}
	state, acc := anchor[1], fr.Element{}
	var total uint64
	for i, p := range ps {
		h := p.header
		if h[0] != fr.NewElement(uint64(i+2)) {
			return fmt.Errorf("round")
		}
		if h[1] != state {
			return fmt.Errorf("handoff")
		}
		if h[4] != acc {
			return fmt.Errorf("transcript")
		}
		if !h[3].IsUint64() || h[3].Uint64() > radius295 {
			return fmt.Errorf("radius")
		}
		total += h[3].Uint64()
		if e := p.verify(vk); e != nil {
			return e
		}
		state, acc = h[2], h[5]
	}
	if total > uint64(cap2101(n)) {
		return fmt.Errorf("budget")
	}
	if anchor != [6]fr.Element{fr.NewElement(2), anchor[1], state, fr.NewElement(total), {}, acc} {
		return fmt.Errorf("anchor")
	}
	return nil
}
func TestVerifyWindow2101(t *testing.T) {
	if os.Getenv("VERIFY2101") != "1" {
		t.Skip("offline")
	}
	key := func(n int) groth16.VerifyingKey {
		k := groth16.NewVerifyingKey(outer292)
		must295(t, load(fmt.Sprintf("key%d.vk", n), k))
		return k
	}
	single := key(1)
	var ps []packet2101
	for i := 0; i < 7; i++ {
		ps = append(ps, packetFrom2101(t, fmt.Sprintf("w%d", i)))
	}
	stale := packetFrom2101(t, "rollback")
	must295(t, stale.verify(single))
	for _, n := range []int{2, 4, 7} {
		mono := packetFrom2101(t, fmt.Sprintf("mono%d", n))
		vk := key(n)
		run := func(split bool) error {
			if split {
				return join2101(n, mono.header, ps[:n], single)
			}
			return mono.verify(vk)
		}
		must295(t, run(false))
		must295(t, run(true))
		for i := 0; i < 20; i++ {
			for _, split := range []bool{i%2 == 0, i%2 != 0} {
				start := time.Now()
				e := run(split)
				elapsed := time.Since(start)
				must295(t, e)
				fmt.Println("verify", n, split, elapsed.Nanoseconds())
			}
		}
		reject := func(label, reason string, b []packet2101) {
			e := join2101(n, mono.header, b, single)
			if e == nil || (reason != "" && e.Error() != reason) {
				t.Fatal(label, e)
			}
			fmt.Println("rejected", n, label)
		}
		clone := func() []packet2101 { return append([]packet2101(nil), ps[:n]...) }
		b := clone()
		b[1] = stale
		reject("rollback", "handoff", b)
		b = clone()
		b[1] = ps[0]
		reject("repeat", "round", b)
		b = clone()
		b[1] = ps[2]
		reject("skip", "round", b)
		b = clone()
		b[0], b[1] = b[1], b[0]
		reject("swap", "round", b)
		reject("truncate", "length", ps[:n-1])
		b = clone()
		b[1].raw = append(append([]byte(nil), b[1].raw...), 0)
		reject("trailing", "trailing bytes", b)
		b = clone()
		b[1].header[4] = fr.Element{}
		reject("transcript", "transcript", b)
		b = clone()
		b[1].header[2] = fr.Element{}
		reject("tamper", "", b)
	}
}
