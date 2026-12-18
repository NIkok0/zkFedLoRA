package main

import "zkfedlora/proof/internal/layout"

// These aliases keep circuit dimensions constant in array types.
const (
	rank           = layout.Rank
	openingRows    = layout.OpeningRows
	inputWidth     = layout.InputWidth
	outputWidth    = layout.OutputWidth
	batch          = layout.Batch
	minimumTerms   = layout.MinimumTerms
	triangularTail = layout.TriangularTail
)
