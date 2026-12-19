package main

import (
	"fmt"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/std/rangecheck"
	"math/big"
	"zkfedlora/proof/internal/aggregation"
)

// The verifier supplies the authorized public low8 sketch. This relation
// does not attest its calibration data or the choice of eigenvectors.
type activationCircuit struct {
	Base         aggregationErrorCircuit
	X            [8 * 64]frontend.Variable `gnark:",public"`
	Tail         frontend.Variable         `gnark:",public"`
	BatchFactors bool                      `gnark:"-"`
	BatchMetric  bool                      `gnark:"-"`
	SeparateGram bool                      `gnark:"-"`
}

func (c *activationCircuit) Define(api frontend.API) error {
	b := &c.Base
	if c.BatchFactors && !c.BatchMetric {
		return fmt.Errorf("joint table requires metric checks")
	}
	if inputWidth != 64 || outputWidth != 64 || rank > 8 || len(b.Clients) != 4 ||
		len(b.Candidate.A) != 64*rank || b.budget != nil || len(b.activeRanks) != 0 || b.BlockSize != 0 ||
		api.Compiler().Field().Cmp(curve.ScalarField()) != 0 {
		return fmt.Errorf("expected width 64, four equal clients and a common rank up to eight on BN254")
	}
	for _, w := range b.Weights {
		api.AssertIsEqual(w, 1)
	}
	api.AssertIsEqual(b.Threshold, 1180591620717411)
	return b.defineResidual(api, c)
}

func sumSquares(api frontend.API, t tensor) frontend.Variable {
	s := frontend.Variable(0)
	for _, a := range t.values {
		s = api.Add(s, api.Mul(a, a))
	}
	return s
}

// Return ||UV||² and ||(XU)V||² using a shared upper triangle of VVᵀ.
func sharedActivationGram(api frontend.API, u, v, z tensor) (frontend.Variable, frontend.Variable) {
	p, q := frontend.Variable(0), frontend.Variable(0)
	dot := func(t tensor, i, j int) frontend.Variable {
		s := frontend.Variable(0)
		for k := range t.rows {
			s = api.Add(s, api.Mul(t.at(k, i), t.at(k, j)))
		}
		return s
	}
	vt := v.transpose()
	for i := range u.cols {
		for j := i; j < u.cols; j++ {
			d := dot(vt, i, j)
			if i != j {
				d = api.Mul(2, d)
			}
			p = api.Add(p, api.Mul(d, dot(u, i, j)))
			q = api.Add(q, api.Mul(d, dot(z, i, j)))
		}
	}
	return p, q
}

func (c *activationCircuit) check(api frontend.API, u, v tensor) error {
	x := tensor{c.X[:], 8, 64}
	api.ToBinary(c.Tail, 49)
	if c.BatchMetric {
		rc := rangecheck.New(api, rangecheck.WithBaseLength(8))
		if c.BatchFactors {
			// The same table covers every digit passed to encodeCheckedTensor.
			add := func(values []frontend.Variable) {
				for _, v := range values {
					rc.Check(api.Add(v, statementValueBias), valueBits)
				}
			}
			for i := range c.Base.Clients {
				add(c.Base.Clients[i].A[:])
				add(c.Base.Clients[i].B[:])
			}
			add(c.Base.Candidate.A)
			add(c.Base.Candidate.B)
		}
		for _, a := range c.X {
			rc.Check(api.Add(a, 1<<28), 29)
		}
	} else {
		for _, a := range c.X {
			biasedBits(api, a, 29)
		}
	}
	trace := api.Add(api.Mul(64, c.Tail), sumSquares(api, x))
	api.AssertIsDifferent(trace, 0)
	var p, q frontend.Variable
	if !c.Base.LowRank {
		e := mul(api, u, v)
		p, q = sumSquares(api, e), sumSquares(api, mul(api, x, e))
	} else {
		z := mul(api, x, u)
		if c.SeparateGram {
			p = aggregation.Gram(api, u.values, v.values, u.cols, u.cols)
			q = aggregation.Gram(api, z.values, v.values, u.cols, u.cols)
		} else {
			p, q = sharedActivationGram(api, u, v, z)
		}
	}
	// R entries <= 2^68 (signed 32-bit factors, four unit weights, rank <=8).
	// XR entries <= 2^102. The 512 squares plus tail*p are <2^214.
	// Both sides after scaling fit below 2^238; negative slack cannot pass
	// the 240-bit check in BN254. The Q24 factors give a Q48 metric.
	api.ToBinary(api.Sub(c.Base.Threshold, p), aggregationErrorNormBits(4, rank))
	energy := api.Add(api.Mul(c.Tail, p), q)
	rhs := api.Mul(new(big.Int).Lsh(big.NewInt(1), 68), trace)
	api.ToBinary(api.Sub(rhs, api.Mul(64*500*500, energy)), 240)
	return nil
}
