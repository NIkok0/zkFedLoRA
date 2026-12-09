package opening

import (
	"fmt"
	"math/bits"
	"time"
)

// PrivateMeasurement summarizes a private matrix graph with commitment cost separated.
type PrivateMeasurement struct {
	Graph, Mode                                 string
	Witness, Commit, Prove, Verify              time.Duration
	RelationBytes, OpeningBytes, StatementBytes int
}

// PrivateTrial measures exactly one independently verified prover invocation.
type PrivateTrial struct {
	PrivateMeasurement
	Trial                                                          int
	ProveRelations, ProveOpenings, VerifyRelations, VerifyOpenings time.Duration
	OutputDigest                                                   [32]byte
	OpeningProfile                                                 OpeningProfile
}

func privateFixture(n, d, r int) ProjectionInputs {
	inputs := fixture(n, d, r)
	return ProjectionInputs{inputs["X"].data, inputs["G"].data, inputs["A"].data, inputs["B"].data}
}

func privateOutputDigest(witness map[string]matrix) [32]byte {
	t := newTranscript("benchmark-output")
	for _, name := range []string{"DeltaY", "GradA", "GradB", "DeltaX"} {
		result := witness[name]
		t.absorb("tensor", []byte(name))
		t.integer("rows", result.rows)
		t.integer("cols", result.cols)
		for _, element := range result.data {
			t.field("value", element)
		}
	}
	return t
}

// BenchmarkPrivateSamples returns every measured trial after one warmup of the same variant.
func BenchmarkPrivateSamples(config MatrixConfig, repetitions int) ([]PrivateTrial, error) {
	return benchmarkPrivateSamples(config, repetitions, false)
}

// ProfilePrivateSamples records the duration of each hidden opening stage.
func ProfilePrivateSamples(config MatrixConfig, repetitions int) ([]PrivateTrial, error) {
	return benchmarkPrivateSamples(config, repetitions, true)
}

func benchmarkPrivateSamples(config MatrixConfig, repetitions int, profileOpenings bool) ([]PrivateTrial, error) {
	n, d, r := config.Tokens, config.Width, config.Rank
	if err := checkBenchmark(n, d, r, repetitions); err != nil {
		return nil, err
	}
	p, err := NewMatrixProofSystem(config)
	if err != nil {
		return nil, err
	}
	inputs := privateFixture(n, d, r)
	header := PrivateMeasurement{Graph: p.g.name, Mode: "per_point", RelationBytes: len(privateMagic),
		StatementBytes: 32 + compressedPointSize*len(p.g.order)}
	if config.BatchOpenings {
		header.Mode = "batched_per_tensor"
	}
	for _, relation := range p.g.relations {
		header.RelationBytes += relationBytes(bits.Len(uint(p.g.dim(relation.left).cols)) - 1)
	}
	context := newTranscript("private-benchmark")
	results := make([]PrivateTrial, 0, repetitions)
	var digest [32]byte
	for trial := 0; trial <= repetitions; trial++ {
		row := PrivateTrial{PrivateMeasurement: header, Trial: trial}
		start := time.Now()
		witness, err := p.witness(inputs)
		row.Witness = time.Since(start)
		if err != nil {
			return nil, err
		}

		start = time.Now()
		statement, blinds, err := p.commit(context, witness)
		row.Commit = time.Since(start)
		if err != nil {
			return nil, err
		}

		start = time.Now()
		var profile *OpeningProfile
		if profileOpenings {
			profile = &row.OpeningProfile
		}
		proof, err := p.provePhases(statement, witness, blinds, func() { row.ProveRelations = time.Since(start) }, profile)
		row.Prove = time.Since(start)
		row.ProveOpenings = row.Prove - row.ProveRelations
		if err != nil {
			return nil, err
		}

		start = time.Now()
		valid := p.verifyPhases(statement, proof, func() { row.VerifyRelations = time.Since(start) })
		row.Verify = time.Since(start)
		row.VerifyOpenings = row.Verify - row.VerifyRelations
		if !valid {
			return nil, fmt.Errorf("verification failed for %s/%s", row.Graph, row.Mode)
		}

		row.OpeningBytes = len(proof) - row.RelationBytes
		if trial > 0 {
			results = append(results, row)
		}
		if trial == repetitions {
			digest = privateOutputDigest(witness)
		}
	}
	for i := range results {
		results[i].OutputDigest = digest
	}
	return results, nil
}

// BenchmarkPrivate preserves the median-only interface for the existing CLI.
func BenchmarkPrivate(n, d, r, repetitions int) ([]PrivateMeasurement, error) {
	var results []PrivateMeasurement
	for _, dense := range []bool{true, false} {
		for _, batch := range []bool{false, true} {
			samples, err := BenchmarkPrivateSamples(MatrixConfig{n, d, r, dense, batch}, repetitions)
			if err != nil {
				return nil, err
			}
			row := samples[0].PrivateMeasurement
			var witness, commit, prove, verify []time.Duration
			for _, sample := range samples {
				witness = append(witness, sample.Witness)
				commit = append(commit, sample.Commit)
				prove = append(prove, sample.Prove)
				verify = append(verify, sample.Verify)
			}
			row.Witness, row.Commit, row.Prove, row.Verify = median(witness), median(commit), median(prove), median(verify)
			results = append(results, row)
		}
	}
	return results, nil
}
