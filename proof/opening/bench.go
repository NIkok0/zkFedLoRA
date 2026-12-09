package opening

import (
	"fmt"
	"math/rand"
	"sort"
	"time"
)

// Measurement separates witness construction, matrix commitments and proof costs.
// Payload bytes are compressed points and canonical scalars with a known layout.
type Measurement struct {
	Graph, OpeningMode                           string
	Witness, Commit, Prove, Verify               time.Duration
	SumcheckBytes, OpeningBytes, CommitmentBytes int
}

func fixture(n, d, r int) map[string]matrix {
	rng := rand.New(rand.NewSource(8743))
	makeInput := func(rows, cols int) matrix {
		result := newMatrix(rows, cols)
		for i := range result.data {
			result.data[i].SetInt64(rng.Int63n(1<<17) - (1 << 16))
		}
		return result
	}
	return map[string]matrix{
		"X": makeInput(n, d), "G": makeInput(n, d), "A": makeInput(r, d), "B": makeInput(d, r),
	}
}

func (g graph) commit(p basis, witness map[string]matrix) commitments {
	result := make(commitments, len(g.order))
	for _, name := range g.order {
		values := witness[name].data
		result[name] = msm(p.g[:len(values)], values)
	}
	return result
}

func median(samples []time.Duration) time.Duration {
	sort.Slice(samples, func(i, j int) bool { return samples[i] < samples[j] })
	middle := len(samples) / 2
	return (samples[(len(samples)-1)/2] + samples[middle]) / 2
}

func checkBenchmark(n, d, r, repetitions int) error {
	for _, value := range []int{n, d, r} {
		if value <= 0 || value > 64 || value&(value-1) != 0 {
			return fmt.Errorf("dimensions must be powers of two in [1,64]")
		}
	}
	if r > d || repetitions < 1 || repetitions > 20 {
		return fmt.Errorf("require rank <= width and 1 to 20 samples")
	}
	return nil
}

// Benchmark compares two arithmetic schedules and two opening strategies.
func Benchmark(n, d, r, repetitions int) ([]Measurement, error) {
	if err := checkBenchmark(n, d, r, repetitions); err != nil {
		return nil, err
	}
	keys, err := newBasis(max(n*d, d*d))
	if err != nil {
		return nil, err
	}
	dense, lowRank := projectionGraph(n, d, r, false), projectionGraph(n, d, r, true)
	inputs := fixture(n, d, r)
	denseWitness, lowWitness := dense.fillWitness(inputs), lowRank.fillWitness(inputs)
	for _, output := range []string{"DeltaY", "GradA", "GradB", "DeltaX"} {
		for i, v := range denseWitness[output].data {
			if !v.Equal(&lowWitness[output].data[i]) {
				return nil, fmt.Errorf("arithmetic schedules differ for %s", output)
			}
		}
	}
	var output []Measurement
	for _, g := range []graph{dense, lowRank} {
		for _, batched := range []bool{false, true} {
			measured := Measurement{Graph: g.name, OpeningMode: "per_point", CommitmentBytes: 32 * len(g.order)}
			if batched {
				measured.OpeningMode = "batched_per_tensor"
			}
			var witnessTimes, commitTimes, proveTimes, verifyTimes []time.Duration
			for trial := 0; trial <= repetitions; trial++ {
				start := time.Now()
				witness := g.fillWitness(inputs)
				witnessTime := time.Since(start)
				start = time.Now()
				committed := g.commit(keys, witness)
				commitTime := time.Since(start)
				start = time.Now()
				proof, err := g.prove(keys, committed, witness, batched)
				if err != nil {
					return nil, err
				}
				proveTime := time.Since(start)
				start = time.Now()
				accepted := g.verify(keys, committed, proof, batched)
				verifyTime := time.Since(start)
				if !accepted {
					return nil, fmt.Errorf("verification failed for %s/%s", g.name, measured.OpeningMode)
				}
				measured.SumcheckBytes, measured.OpeningBytes = proof.bytes()
				if trial > 0 {
					witnessTimes = append(witnessTimes, witnessTime)
					commitTimes = append(commitTimes, commitTime)
					proveTimes = append(proveTimes, proveTime)
					verifyTimes = append(verifyTimes, verifyTime)
				}
			}
			measured.Witness, measured.Commit = median(witnessTimes), median(commitTimes)
			measured.Prove, measured.Verify = median(proveTimes), median(verifyTimes)
			output = append(output, measured)
		}
	}
	return output, nil
}
