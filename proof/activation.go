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
	X            [8 * inputWidth]frontend.Variable `gnark:",public"`
	Tail         frontend.Variable                 `gnark:",public"`
	BatchFactors bool                              `gnark:"-"`
	BatchMetric  bool                              `gnark:"-"`
	SeparateGram bool                              `gnark:"-"`
}

func activationDenSquared(n int) *big.Int {
	return new(big.Int).Lsh(big.NewInt(int64(n*n)), 64)
}

func activationLimit(n int) *big.Int {
	return new(big.Int).Quo(activationDenSquared(n), big.NewInt(500*500))
}

func (c *activationCircuit) Define(api frontend.API) error {
	b := &c.Base
	if c.BatchFactors && !c.BatchMetric {
		return fmt.Errorf("joint table requires metric checks")
	}
	if inputWidth != outputWidth || inputWidth < 64 || inputWidth > 512 || inputWidth&(inputWidth-1) != 0 ||
		rank > 16 || len(b.Clients) < 2 || len(b.Clients) > 16 ||
		len(b.Candidate.A) != outputWidth*rank || b.budget != nil || len(b.activeRanks) != 0 || b.BlockSize != 0 ||
		api.Compiler().Field().Cmp(curve.ScalarField()) != 0 {
		return fmt.Errorf("unsupported equal-weight activation shape on BN254")
	}
	for _, w := range b.Weights {
		api.AssertIsEqual(w, 1)
	}
	api.AssertIsEqual(b.Threshold, activationLimit(len(b.Clients)))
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
	x := tensor{c.X[:], 8, inputWidth}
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
	trace := api.Add(api.Mul(inputWidth, c.Tail), sumSquares(api, x))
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
	// At most 16 clients and rank 16 give |R| <= 2^71, |XR| <= 2^108.
	// The sum of 4096 squares plus tail*p is <2^229. Divide both
	// sides by width exactly before multiplying by 500^2.
	n := len(c.Base.Clients)
	api.ToBinary(api.Sub(c.Base.Threshold, p), aggregationErrorNormBits(n, rank))
	energy := api.Add(api.Mul(c.Tail, p), q)
	den := activationDenSquared(n)
	if inputWidth == 64 && n == 4 && rank <= 8 {
		// Preserve the P3.2.14 circuit and its 240-bit comparison.
		api.ToBinary(api.Sub(api.Mul(den, trace), api.Mul(64*500*500, energy)), 240)
	} else {
		divisor := new(big.Int).Quo(den, big.NewInt(int64(inputWidth)))
		api.ToBinary(api.Sub(api.Mul(divisor, trace), api.Mul(500*500, energy)), 248)
	}
	return nil
}
