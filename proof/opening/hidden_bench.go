package opening

import (
	"fmt"
	"time"
)

// OpeningMeasurement covers only commitments and openings for U and V.
type OpeningMeasurement struct {
	Privacy, Mode               string
	Commit, Prove, Verify       time.Duration
	ProofBytes, CommitmentBytes int
}

type sharedTensor struct {
	context transcript
	values  []scalar
	queries []claim
}

func sharedTensors(n, d, r int) ([]sharedTensor, error) {
	g := projectionGraph(n, d, r, true)
	witness := g.fillWitness(fixture(n, d, r))
	bases, err := newBasis(max(n*d, d*d))
	if err != nil {
		return nil, err
	}
	context := g.context(g.commit(bases, witness))
	queries := make(map[string][]claim)
	for i, relation := range g.relations {
		proof := proveMultiply(context, i, relation.left.matrix(witness), relation.right.matrix(witness), witness[relation.out])
		if !g.relationClaims(context, i, proof, queries) {
			return nil, fmt.Errorf("matrix fixture rejected for %s", relation.out)
		}
	}
	tensors := make([]sharedTensor, 0, 2)
	for _, name := range []string{"U", "V"} {
		local := context
		local.absorb("opening-tensor", []byte(name))
		tensors = append(tensors, sharedTensor{local, witness[name].data, queries[name]})
	}
	return tensors, nil
}

func (row *OpeningMeasurement) transparent(p basis, tensor sharedTensor, batched bool) error {
	start := time.Now()
	commitment := msm(p.g, tensor.values)
	row.Commit += time.Since(start)
	row.CommitmentBytes += 32
	for _, group := range openingGroups(tensor.queries, batched) {
		start = time.Now()
		proof, err := p.open(tensor.context, commitment, tensor.values, group)
		row.Prove += time.Since(start)
		if err != nil {
			return err
		}
		start = time.Now()
		accepted := p.verify(tensor.context, commitment, len(tensor.values), group, proof)
		row.Verify += time.Since(start)
		if !accepted {
			return fmt.Errorf("transparent opening verification failed")
		}
		row.ProofBytes += proof.bytes()
	}
	return nil
}

func (row *OpeningMeasurement) hidden(p HiddenParameters, tensor sharedTensor, batched bool) error {
	start := time.Now()
	commitment, blind, err := p.CommitVector(tensor.values)
	if err != nil {
		return err
	}
	statement := HiddenStatement{Context: tensor.context, Tensor: commitment}
	witness := HiddenWitness{Values: tensor.values, TensorBlind: blind}
	for _, query := range tensor.queries {
		valueCommitment, valueBlind, err := p.CommitEvaluation(query.result)
		if err != nil {
			return err
		}
		statement.Claims = append(statement.Claims, HiddenClaim{query.at, valueCommitment})
		witness.EvaluationBlinds = append(witness.EvaluationBlinds, valueBlind)
	}
	row.Commit += time.Since(start)
	row.CommitmentBytes += 32 * (1 + len(statement.Claims))
	groupSize := 1
	if batched {
		groupSize = len(statement.Claims)
	}
	for i := 0; i < len(statement.Claims); i += groupSize {
		subStatement, subWitness := statement, witness
		subStatement.Claims = statement.Claims[i : i+groupSize]
		subWitness.EvaluationBlinds = witness.EvaluationBlinds[i : i+groupSize]
		start = time.Now()
		proof, err := p.Prove(subStatement, subWitness)
		row.Prove += time.Since(start)
		if err != nil {
			return err
		}
		start = time.Now()
		accepted := p.Verify(subStatement, proof)
		row.Verify += time.Since(start)
		if !accepted {
			return fmt.Errorf("hidden opening verification failed")
		}
		row.ProofBytes += len(proof)
	}
	return nil
}

// BenchmarkSharedOpenings compares identical U/V points across privacy and batching modes.
// Fixture Sumcheck transcripts are public and are used only to select the query points.
func BenchmarkSharedOpenings(n, d, r, repetitions int) ([]OpeningMeasurement, error) {
	if err := checkBenchmark(n, d, r, repetitions); err != nil {
		return nil, err
	}
	tensors, err := sharedTensors(n, d, r)
	if err != nil {
		return nil, err
	}
	parameters, err := NewHiddenParameters(n * r)
	if err != nil {
		return nil, err
	}
	var result []OpeningMeasurement
	for _, hidden := range []bool{false, true} {
		for _, batch := range []bool{false, true} {
			privacy, mode := "transparent", "per_point"
			if hidden {
				privacy = "hidden"
			}
			if batch {
				mode = "batched_per_tensor"
			}
			var row OpeningMeasurement
			var commits, proves, verifies []time.Duration
			for trial := 0; trial <= repetitions; trial++ {
				row = OpeningMeasurement{Privacy: privacy, Mode: mode}
				for _, tensor := range tensors {
					if hidden {
						err = row.hidden(parameters, tensor, batch)
					} else {
						err = row.transparent(parameters.basis, tensor, batch)
					}
					if err != nil {
						return nil, err
					}
				}
				if trial > 0 {
					commits = append(commits, row.Commit)
					proves = append(proves, row.Prove)
					verifies = append(verifies, row.Verify)
				}
			}
			row.Commit, row.Prove, row.Verify = median(commits), median(proves), median(verifies)
			result = append(result, row)
		}
	}
	return result, nil
}
