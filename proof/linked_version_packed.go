//go:build zkfed_reuse_statement && zkfed_pack_bridge_trace

package main

const (
	linkedMagic            = "ZTL3"
	linkedChallengeVersion = "v3"
	traceDomain            = 4
	firstTraceHashedTensor = 4
	packedBridgeTrace      = true
)
