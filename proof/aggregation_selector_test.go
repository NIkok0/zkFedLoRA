package main

import (
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

func TestAggregationSelector(t *testing.T) {
	for _, tc := range [][5]int{{0, 1, 2, 1, 1}, {1, 513, 2, 1, 1}, {1, 1, 65, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 2, 17, 1}, {1, 1, 2, 1, 0}} {
		if _, err := selectAggregation(tc[0], tc[1], tc[2], tc[3], tc[4]); err == nil {
			t.Fatal(tc)
		}
	}
	for _, d := range []int{32, 64, 128, 256, 512} {
		for _, r := range []int{2, 4, 8, 16} {
			for n := 2; n <= 64; n++ {
				a, err := selectAggregation(d, d, n, r, r)
				if err != nil || (a.Mode == "low-rank") != ((n+1)*r < d) {
					t.Fatal(d, r, n, a, err)
				}
			}
		}
	}
	// 2*3*6/(3+6+1) = 3.6. Changing the output rank crosses the boundary.
	a, _ := selectAggregation(3, 6, 2, 1, 1)
	b, _ := selectAggregation(3, 6, 2, 1, 2)
	if a.Mode != "low-rank" || b.Mode != "dense" {
		t.Fatal(a, b)
	}
	tie, _ := selectAggregation(4, 5, 3, 1, 1)
	if tie.Dense != tie.Gram || tie.Mode != "dense" {
		t.Fatal(tie)
	}
}

func TestAdaptiveRegistry(t *testing.T) {
	if inputWidth != 16 || outputWidth != 16 || rank != 4 || !packedStatementTensors {
		t.Skip("width 16, rank 4, packed statements")
	}
	root := t.TempDir()
	spec := adaptivePrefix + root
	must := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	reject := func(err error) {
		t.Helper()
		if err == nil {
			t.Fatal("expected rejection")
		}
	}
	var previous []byte
	for _, n := range []int{2, 3} {
		dir := t.TempDir()
		file := func(s string) string { return filepath.Join(dir, s) }
		count := strconv.Itoa(n)
		must(run([]string{"setup-aggregation-error", root, "adaptive", count}))
		receipt := roundResult{StateDigest: strings.Repeat("01", 32)}
		adapter := roundAdapter{A: make([]int64, rank*outputWidth), B: make([]int64, rank*inputWidth)}
		adapter.A[0] = 1
		adapter.B[0] = 2
		w := aggregationErrorWitness{Candidate: adapter}
		args := []string{"plan-aggregation-error", file("receipt"), file("candidate")}
		for i := 1; i <= n; i++ {
			receipt.Accepted = append(receipt.Accepted, acceptedClient{ID: uint64(i), AdapterDigest: hexDigest(adapter.digest())})
			w.Clients = append(w.Clients, adapter)
			args = append(args, "1")
		}
		must(saveFixtureJSON(file("receipt"), receipt))
		must(saveFixtureJSON(file("candidate"), adapter))
		must(saveFixtureJSON(file("witness"), w))
		must(run(append(args, "0", file("plan"))))
		must(run([]string{"prove-aggregation-error", spec, file("plan"), file("witness"), file("proof")}))
		verify := func() error {
			return run([]string{"verify-aggregation-error", spec, file("receipt"), file("plan"), file("candidate"), file("proof")})
		}
		must(verify())
		must(run([]string{"bench-resident-aggregation-error", spec, file("plan"), file("witness"), file("samples"), "1"}))
		must(verifyAggregationError(spec, file("receipt"), file("plan"), file("candidate"), file("samples/proof-1.bin")))
		p, c, err := loadAggregationErrorPlan(file("plan"))
		must(err)
		path, vk, err := adaptiveKeys(spec, &c)
		must(err)
		if c.LowRank != (n == 2) {
			t.Fatal("wrong circuit")
		}
		if previous != nil {
			must(os.WriteFile(filepath.Join(path, "vk.bin"), previous, 0600))
			reject(verify())
			must(os.WriteFile(filepath.Join(path, "vk.bin"), vk, 0600))
		}
		previous = vk
		p.MaxSquaredResidual = "1"
		must(saveFixtureJSON(file("changed"), p))
		reject(verifyAggregationError(spec, file("receipt"), file("changed"), file("candidate"), file("proof")))
		must(verify())
		var pin aggregationPin
		must(readRoundJSON(path+".json", 1024, &pin))
		pin.ID += "changed"
		must(os.Remove(path + ".json"))
		must(saveFixtureJSON(path+".json", pin))
		reject(verify())
	}
}
