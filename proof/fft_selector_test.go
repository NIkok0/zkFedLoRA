//go:build (zkfed_width16 || zkfed_width32 || zkfed_width64) && (zkfed_rank2 || zkfed_rank4 || zkfed_rank8) && zkfed_packed_statement

package main

import (
	"os"
	"path/filepath"
	"testing"
)

// Fresh shapes disjoint from both historical P2.7.3 timing panels.
func TestFFTSelector298(t *testing.T) {
	if os.Getenv("FFT_SELECTOR298") != "1" {
		t.Skip("offline")
	}
	counts := map[[2]int][]int{
		{16, 8}: {2, 3, 4, 6},
		{16, 4}: {4, 6, 9, 12},
		{32, 4}: {5, 8, 10, 11},
		{32, 2}: {8, 11, 12, 16},
		{64, 2}: {2, 3, 4, 5},
	}[[2]int{inputWidth, rank}]
	if len(counts) == 0 {
		t.Fatal("unregistered shape")
	}
	measureAggregationPairs(t, counts, true)
}

// Ensure the registry accepts exactly the shapes exported for this binary.
func TestFFTRegistry298(t *testing.T) {
	root := os.Getenv("FFT_REGISTRY298")
	if root == "" {
		t.Skip("offline")
	}
	var p aggregationBackendPolicy
	if err := readRoundJSON(filepath.Join(root, "policy.json"), 1<<20, &p); err != nil {
		t.Fatal(err)
	}
	if len(p.Modes) != 20 {
		t.Fatal("unexpected policy size")
	}
	for n := 2; n <= maxAggregationClients; n++ {
		want, ok := p.Modes[backendShape(n, rank)]
		_, c, err := registeredCircuit(backendPrefix+root, n, rank)
		if !ok {
			if err == nil {
				t.Fatal("accepted unregistered shape", n)
			}
			continue
		}
		if err != nil || c.LowRank != (want == "low-rank") {
			t.Fatal(n, want, err)
		}
	}
}
