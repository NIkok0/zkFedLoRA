//go:build zkfed_reuse_statement

package main

const (
	linkedMagic            = "ZTL2"
	linkedChallengeVersion = "v2"
	traceDomain            = 3
	// X and G are bound by the input digest, A and B by the starting adapter
	// digest. The complete statement enters both challenges.
	firstTraceHashedTensor = 4
)
