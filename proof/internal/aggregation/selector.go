package aggregation

import "fmt"

const MaxClients = 64

// Choice counts only the residual kernels. The hard bounds keep both products
// below 2^31 even at 512 x 512 with 64 rank-16 clients and rank-16 output.
type Choice struct {
	Dense, Gram int64
	Mode        string
}

func Select(m, n, clients, r, out int) (Choice, error) {
	if m < 1 || n < 1 || m > 512 || n > 512 || clients < 2 || clients > MaxClients || r < 1 || r > 16 || out < 1 || out > 16 {
		return Choice{}, fmt.Errorf("unsupported aggregation shape")
	}
	k := int64(clients*r + out)
	a := Choice{int64(m*n) * (k + 1), k * (k + 1) * int64(m+n+1) / 2, "dense"}
	if a.Gram < a.Dense {
		a.Mode = "low-rank"
	}
	return a, nil
}
