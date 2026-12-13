//go:build zkfed_split9 && zkfed_rank9 && zkfed_reuse_statement && zkfed_pack_bridge_trace && zkfed_bridge_sponge && !zkfed_joint9

package main

import "zkfedlora/proof/opening"

const linkedMagic = "ZTS9"
const linkedChallengeVersion = "split9-v1"

func linkedMatrixSystem() (*opening.MatrixProofSystem, error) {
	return opening.NewSplitNine(batch, bridgeWidth, true)
}
