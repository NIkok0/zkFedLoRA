package opening

import "time"

// OpeningProfile measures the prover's hidden opening work in one matrix proof.
// Matrix framing and small transcript operations outside these stages account
// for the remainder of the opening wall time.
type OpeningProfile struct {
	Statement, MLE, EvaluationMSM, WitnessChecks, MaskAndResponse time.Duration
	IPACrossTerms, IPAScalarFold, IPAGeneratorFold, Encoding      time.Duration
}

// lap advances a timing checkpoint without reading the clock outside profiling.
func lap(start *time.Time, stage *time.Duration) {
	now := time.Now()
	*stage += now.Sub(*start)
	*start = now
}
