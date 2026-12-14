package main

import "fmt"

// Counts only the residual kernels. The hard bounds keep both products
// below 2^31 even at 512 x 512 with 64 rank-16 clients and rank-16 output.
type aggregationChoice struct {
	Dense, Gram int64
	Mode        string
}

func selectAggregation(m, n, clients, r, out int) (aggregationChoice, error) {
	if m < 1 || n < 1 || m > 512 || n > 512 || clients < 2 || clients > maxAggregationClients || r < 1 || r > 16 || out < 1 || out > 16 {
		return aggregationChoice{}, fmt.Errorf("unsupported aggregation shape")
	}
	k := int64(clients*r + out)
	a := aggregationChoice{int64(m*n) * (k + 1), k * (k + 1) * int64(m+n+1) / 2, "dense"}
	if a.Gram < a.Dense {
		a.Mode = "low-rank"
	}
	return a, nil
}

func aggregationID(c *aggregationErrorCircuit) string {
	mode := "dense"
	if c.LowRank {
		mode = "low-rank"
	}
	return fmt.Sprintf("agg-v1-%dx%d-r%d-o%d-c%d-%s", inputWidth, outputWidth, rank, len(c.Candidate.A)/outputWidth, len(c.Clients), mode)
}
