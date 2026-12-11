//go:build zkfed_reuse_statement && zkfed_pack_bridge_trace && zkfed_bridge_sponge

package main

const (
	linkedMagic            = "ZTL4"
	linkedChallengeVersion = "v4"
	traceDomain            = 5
	maskDomain             = 6
	firstTraceHashedTensor = 4
	packedBridgeTrace      = true
	spongeBridge           = true
)
