//go:build zkfed_width64 && (zkfed_rank4 || zkfed_rank5) && zkfed_packed_statement

package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"zkfedlora/proof/internal/processmetrics"
)

// Offline harness. Verification needs only regenerated plans, VK and proofs.
func TestHierarchyBatch(t *testing.T) {
	mode := os.Getenv("HIERARCHY_ACTION")
	if mode == "" {
		t.Skip("offline hierarchy experiment")
	}
	check := func(err error) {
		if err != nil {
			t.Fatal(err)
		}
	}
	if mode == "digest" {
		var xs []roundAdapter
		check(readRoundJSON("adapters.json", 8<<20, &xs))
		var hashes []string
		for _, x := range xs {
			k := len(x.A) / outputWidth
			if (k != 4 && k != 5) || !x.validAtRank(k) {
				t.Fatal("invalid factor")
			}
			hashes = append(hashes, hexDigest(x.digestAtRank(k)))
		}
		data, err := json.Marshal(hashes)
		check(err)
		check(os.WriteFile("digests.json", data, 0600))
		return
	}
	shape := os.Getenv("HIERARCHY_SHAPE")
	if shape != fmt.Sprintf("%d-5", rank) && shape != fmt.Sprintf("%d-4", rank) {
		t.Fatal("unexpected shape")
	}
	ids, err := os.ReadFile(shape + ".txt")
	check(err)
	var run func(string, string, string) error
	switch mode {
	case "prove":
		p, err := loadGroth16Prover("k"+shape, nil)
		check(err)
		run = func(plan, id, out string) error {
			return proveAggregationErrorWith(plan, id+".private", out, p.proveAssignment)
		}
	case "verify":
		vk, err := loadGroth16Key("vk" + shape)
		check(err)
		run = func(plan, id, out string) error {
			_, c, err := loadAggregationErrorPlan(plan)
			check(err)
			raw, err := os.ReadFile(out)
			check(err)
			return verifyGroth16WithKey(vk, &c, raw)
		}
	default:
		t.Fatal("unexpected mode")
	}
	for _, id := range strings.Fields(string(ids)) {
		if filepath.Base(id) != id {
			t.Fatal("invalid ID")
		}
		start := time.Now()
		if err := run(id+".plan", id, id+".proof"); err != nil {
			t.Fatalf("rejected %s: %v", id, err)
		}
		fmt.Printf("NODE %s %s %s %d\n", mode, shape, id, time.Since(start).Microseconds())
	}
	if mode == "prove" && os.Getenv("HIERARCHY_RSS") == "1" {
		peak, err := processmetrics.PeakRSSKiB()
		check(err)
		check(os.WriteFile(shape+".rss", []byte(fmt.Sprintln(peak)), 0600))
	}
}
