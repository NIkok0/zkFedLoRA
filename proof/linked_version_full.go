//go:build !zkfed_reuse_statement

package main

const (
	linkedMagic            = "ZTL1"
	linkedChallengeVersion = "v1"
	traceDomain            = 1
	maskDomain             = 2
	firstTraceHashedTensor = 0
	packedBridgeTrace      = false
	spongeBridge           = false
)
