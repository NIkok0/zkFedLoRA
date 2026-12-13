//go:build !zkfed_split9 && zkfed_rank9 && zkfed_reuse_statement && zkfed_pack_bridge_trace && zkfed_bridge_sponge && zkfed_joint9

package main

import "zkfedlora/proof/opening"

const linkedMagic = "ZTP9"
const linkedChallengeVersion = "padded-joint9-v1"

func linkedMatrixSystem() (*opening.MatrixProofSystem, error) {
	return opening.NewJointPaddedNine(batch, bridgeWidth, true)
}
