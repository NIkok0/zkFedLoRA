package main

import "github.com/consensys/gnark/frontend"

// Traverse the upper triangle of the concatenated rank axis in tiles.
// For off-diagonal tiles all entries contribute twice, including interactions
// with the negatively weighted candidate. gramEntry applies this factor.
// Never square or range-check a tile subtotal: cross terms can be negative.
func blockGramAggregationError(api frontend.API, u, v tensor, size int) frontend.Variable {
	total := frontend.Variable(0)
	for a := 0; a < u.cols; a += size {
		for b := a; b < u.cols; b += size {
			tile := frontend.Variable(0)
			for i := a; i < min(a+size, u.cols); i++ {
				for j := max(i, b); j < min(b+size, u.cols); j++ {
					tile = api.Add(tile, gramEntry(api, u, v, i, j))
				}
			}
			total = api.Add(total, tile)
		}
	}
	return total
}
