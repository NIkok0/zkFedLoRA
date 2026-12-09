package opening

import (
	"fmt"
	"math/bits"
	"time"
)

// PrivateMeasurement includes the whole private matrix graph, with commitment cost separated.
type PrivateMeasurement struct {
	Graph, Mode                                 string
	Witness, Commit, Prove, Verify              time.Duration
	RelationBytes, OpeningBytes, StatementBytes int
}

func privateFixture(n, d, r int) ProjectionInputs {
	inputs := fixture(n, d, r)
	return ProjectionInputs{inputs["X"].data, inputs["G"].data, inputs["A"].data, inputs["B"].data}
}

// BenchmarkPrivate compares the private dense and low-rank graphs under both opening policies.
func BenchmarkPrivate(n, d, r, repetitions int) ([]PrivateMeasurement, error) {
	if err := checkBenchmark(n, d, r, repetitions); err != nil {
		return nil, err
	}
	inputs := privateFixture(n, d, r)
	var results []PrivateMeasurement
	for _, dense := range []bool{true, false} {
		for _, batch := range []bool{false, true} {
			p, err := NewMatrixProofSystem(MatrixConfig{n, d, r, dense, batch})
			if err != nil {
				return nil, err
			}
			row := PrivateMeasurement{Graph: p.g.name, Mode: "per_point", RelationBytes: len(privateMagic), StatementBytes: 32 + compressedPointSize*len(p.g.order)}
			if batch {
				row.Mode = "batched_per_tensor"
			}
			for _, relation := range p.g.relations {
				row.RelationBytes += relationBytes(bits.Len(uint(p.g.dim(relation.left).cols)) - 1)
			}

			context := newTranscript("private-benchmark")
			var witnesses, commits, proves, verifies []time.Duration
			for trial := 0; trial <= repetitions; trial++ {
				start := time.Now()
				witness, err := p.witness(inputs)
				witnessTime := time.Since(start)
				if err != nil {
					return nil, err
				}
				start = time.Now()
				statement, blinds, err := p.commit(context, witness)
				commitTime := time.Since(start)
				if err != nil {
					return nil, err
				}
				start = time.Now()
				proof, err := p.prove(statement, witness, blinds)
				proveTime := time.Since(start)
				if err != nil {
					return nil, err
				}
				start = time.Now()
				valid := p.Verify(statement, proof)
				verifyTime := time.Since(start)
				if !valid {
					return nil, fmt.Errorf("verification failed for %s/%s", row.Graph, row.Mode)
				}
				row.OpeningBytes = len(proof) - row.RelationBytes
				if trial > 0 {
					witnesses = append(witnesses, witnessTime)
					commits = append(commits, commitTime)
					proves = append(proves, proveTime)
					verifies = append(verifies, verifyTime)
				}
			}
			row.Witness, row.Commit, row.Prove, row.Verify = median(witnesses), median(commits), median(proves), median(verifies)
			results = append(results, row)
		}
	}
	return results, nil
}
