//go:build !zkfed_split9 && !zkfed_joint9 && !zkfed_layout

package main

import "zkfedlora/proof/opening"

func linkedMatrixSystem() (*opening.MatrixProofSystem, error) {
	return opening.NewMatrixProofSystem(opening.MatrixConfig{
		Tokens: batch, Width: bridgeWidth, Rank: openingRows, BatchOpenings: true,
	})
}
