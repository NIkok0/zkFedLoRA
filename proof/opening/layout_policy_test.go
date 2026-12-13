package opening

import (
	"encoding/csv"
	"os"
	"strconv"
	"strings"
	"testing"
)

// Compare the actual graph-based planner to the independent, exhaustive
// serialization model on each measured sequence length and rank.
func TestLayoutPolicies(t *testing.T) {
	path := os.Getenv("ZKFED_POLICY_GRID")
	if path == "" {
		t.Skip("set ZKFED_POLICY_GRID to cost_grid.csv")
	}
	file, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()
	rows, err := csv.NewReader(file).ReadAll()
	if err != nil || len(rows) != 321 {
		t.Fatalf("bad grid: %v", err)
	}
	for i, row := range rows[1:] {
		n, r := 4<<(i/64), i%64+1
		if row[0] != strconv.Itoa(n) || row[1] != strconv.Itoa(r) {
			t.Fatal(row)
		}
		for mode, choose := range []func(int, int, int) (RankLayout, error){ChooseLayout, ChooseBoundedLayout} {
			idx := 2 + mode*6
			layout, err := choose(n, 64, r)
			if err != nil {
				t.Fatal(err)
			}
			m, h, err := layout.Sizes()
			var labels []string
			for _, b := range layout.Blocks {
				labels = append(labels, strconv.Itoa(b))
			}
			if err != nil || strings.Join(labels, "+") != row[idx] || strconv.Itoa(m+h+164) != row[5+4*mode] {
				t.Fatalf("grid mismatch %v: %v", row, layout)
			}
		}
	}
}

func TestBoundedLayout(t *testing.T) {
	for _, tc := range []struct{ n, r, b int }{{4, 5, 4}, {8, 9, 8}, {16, 5, 8}, {32, 9, 16}, {64, 5, 8}} {
		l, err := ChooseBoundedLayout(tc.n, 64, tc.r)
		if err != nil || l.Blocks[0] != tc.b {
			t.Fatalf("unexpected layout %v %v", l, err)
		}
	}
}
