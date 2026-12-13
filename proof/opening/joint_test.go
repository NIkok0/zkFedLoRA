package opening

import (
	"bytes"
	"testing"

	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
)

func TestJointGraph(t *testing.T) {
	for _, tc := range []struct {
		n, d    int
		batched bool
	}{{1, 8, false}, {4, 16, true}, {8, 64, true}} {
		p, err := NewJointNine(tc.n, tc.d, tc.batched)
		if err != nil {
			t.Fatal(err)
		}
		old, err := NewSplitNine(tc.n, tc.d, tc.batched)
		if err != nil {
			t.Fatal(err)
		}
		w, err := p.witness(privateFixture(tc.n, tc.d, 9))
		if err != nil {
			t.Fatal(err)
		}
		st, blinds, err := p.commit([32]byte{1}, w)
		if err != nil {
			t.Fatal(err)
		}
		// Hold even the randomized tensor commitments constant across protocols.
		frame, err := p.prove(st, w, blinds)
		if err != nil || !p.Verify(st, frame) {
			t.Fatalf("joint proof failed: %v", err)
		}
		ref, err := old.prove(st, w, blinds)
		if err != nil || !old.Verify(st, ref) || len(ref) <= len(frame) {
			t.Fatalf("split control failed: %v", err)
		}
		if old.Verify(st, frame) || p.Verify(st, ref) {
			t.Fatal("accepted wrong protocol")
		}
		if tc.d == 64 && (len(ref) != 32524 || len(frame) != 18220) {
			t.Fatalf("unexpected lengths %d %d", len(ref), len(frame))
		}
		altered := st
		altered.Context[0] ^= 1
		if p.Verify(altered, frame) || p.Verify(st, frame[:len(frame)-1]) || p.Verify(st, append(bytes.Clone(frame), 0)) {
			t.Fatal("invalid context or length accepted")
		}
		// Opposite constant errors in U and UTail would cancel under naive summation.
		one := fr.One()
		for i := range w["U"].data {
			v := &w["U"].data[i]
			v.Add(v, &one)
		}
		for i := range w["UTail"].data {
			v := &w["UTail"].data[i]
			v.Sub(v, &one)
		}
		bad, badBlinds, err := p.commit(st.Context, w)
		if err != nil {
			t.Fatal(err)
		}
		if _, err = p.prove(bad, w, badBlinds); err == nil {
			t.Fatal("opposing errors canceled")
		}
	}
}

func TestJointDotResponses(t *testing.T) {
	p, err := NewJointNine(8, 16, true)
	if err != nil {
		t.Fatal(err)
	}
	st, frame, err := p.Prove([32]byte{7}, privateFixture(8, 16, 9))
	if err != nil || !p.Verify(st, frame) {
		t.Fatalf("valid proof failed: %v", err)
	}
	// Check the joint verifier in isolation, before the tensor IPAs.
	verify := func(raw []byte) bool {
		ctx, ok := p.transcript(st)
		wire := relationReader{encoded: raw, offset: len(privateMagic)}
		return ok && p.verifyJoint(ctx, &wire, make(map[string][]pendingOpening))
	}
	if !verify(frame) {
		t.Fatal("joint verification failed")
	}
	// First group has four products over dimension 16 and four rounds.
	offset := len(privateMagic) + 4*compressedPointSize + 4*(6*compressedPointSize+7*fr.Bytes) + (8+5)*compressedPointSize
	for i := 0; i < 9; i++ {
		bad := bytes.Clone(frame)
		start := offset + i*fr.Bytes
		var z scalar
		if err := z.SetBytesCanonical(bad[start : start+fr.Bytes]); err != nil {
			t.Fatal(err)
		}
		one := fr.One()
		z.Add(&z, &one)
		encoded := z.Bytes()
		copy(bad[start:], encoded[:])
		if verify(bad) {
			t.Fatalf("accepted modified dot response %d", i)
		}
	}
}
