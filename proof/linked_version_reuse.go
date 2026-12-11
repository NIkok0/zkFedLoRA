//go:build zkfed_reuse_statement && !zkfed_pack_bridge_trace

package main

const (
	linkedMagic            = "ZTL2"
	linkedChallengeVersion = "v2"
	traceDomain            = 3
	maskDomain             = 2
	// X and G are bound by the input digest, A and B by the starting adapter
	// digest. The complete statement enters both challenges.
	firstTraceHashedTensor = 4
	packedBridgeTrace      = false
	spongeBridge           = false
)
