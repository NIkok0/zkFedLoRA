//go:build zkfed_width16 && (zkfed_rank2 || zkfed_rank4 || zkfed_rank8) && zkfed_packed_statement

package main

import (
	"os"
	"testing"
)

// Post-calibration diagnostic only. Kept separate from the original holdout.
func TestDomainStress(t *testing.T) {
	if os.Getenv("DOMAIN_RUN") != "1" {
		t.Skip("opt-in domain stress")
	}
	measureAggregationPairs(t, map[int][]int{2: {20}, 4: {10, 11}, 8: {5}}[rank], true)
}
