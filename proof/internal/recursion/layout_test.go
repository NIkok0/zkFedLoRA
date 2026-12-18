package recursion

import "testing"

func TestBatchSlot(t *testing.T) {
	// Match the order predeclared in hybrid_summary.py.
	order := []int{0, 4, 9, 1, 5, 8, 2, 6, 10, 3, 7, 11}
	for count := 0; count <= len(order); count++ {
		for i, index := range order {
			r, s := index/4, index%4
			if BatchSlot(nil, false, count, r, s) != (i < count) ||
				BatchSlot(nil, true, count, r, s) != (index < count) {
				t.Fatalf("count=%d round=%d slot=%d", count, r, s)
			}
		}
	}
	for r, n := range []int{3, 3, 2, 1} {
		for slot := range 4 {
			if BatchSlot([]int{3, 3, 2, 1}, true, 0, r, slot) != (slot < n) {
				t.Fatal("per-frame layout must take priority")
			}
		}
	}
}
