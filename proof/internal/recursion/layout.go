package recursion

// BatchSlot maps a public layout to a range-check choice before compilation.
// Explicit per-frame counts take priority over the packed and balanced prefixes.
func BatchSlot(perFrame []int, packed bool, count, round, slot int) bool {
	if perFrame != nil {
		return slot < perFrame[round]
	}
	if packed {
		return 4*round+slot < count
	}
	position := [3][4]int{{0, 3, 6, 9}, {1, 4, 7, 10}, {5, 2, 8, 11}}
	return position[round][slot] < count
}
