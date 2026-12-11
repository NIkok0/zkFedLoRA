//go:build zkfed_reuse_statement && zkfed_pack_bridge_trace && !zkfed_bridge_sponge

package main

const (
	linkedMagic            = "ZTL3"
	linkedChallengeVersion = "v3"
	traceDomain            = 4
	maskDomain             = 2
	firstTraceHashedTensor = 4
	packedBridgeTrace      = true
	spongeBridge           = false
)
