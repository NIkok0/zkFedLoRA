package main

import (
	"bytes"
	"testing"
)

func TestCompactWire(t *testing.T) {
	// Exercise only the framing layer. The two proof payloads are opaque.
	var b linkedBundle
	b.MatrixProof = []byte{1, 2, 3}
	b.ArithmeticProof = []byte{4, 5}
	b.Response[0].SetUint64(42)
	b.BlindResponse.SetUint64(101)
	response := bytes.Repeat([]byte{9}, compactSize())
	raw, err := b.encodeCompact(response)
	if err != nil {
		t.Fatal(err)
	}
	if len(raw) != len(b.encode())-(responseEnd-responseOffset)+len(response) {
		t.Fatal("length")
	}
	decoded, got, err := decodeCompact(raw)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got, response) || !bytes.Equal(decoded.MatrixProof, b.MatrixProof) || !bytes.Equal(decoded.ArithmeticProof, b.ArithmeticProof) || !decoded.Response[0].IsZero() || !decoded.BlindResponse.IsZero() {
		t.Fatal("incorrect sections")
	}
	if _, err := b.encodeCompact(response[1:]); err == nil {
		t.Fatal("bad response length")
	}
	for _, bad := range [][]byte{nil, b.encode(), raw[:len(raw)-1], append(raw, 0)} {
		if _, _, err := decodeCompact(bad); err == nil {
			t.Fatal("bad compact frame")
		}
	}
}
