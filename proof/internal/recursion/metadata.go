package recursion

import (
	"fmt"
	rec "github.com/consensys/gnark/std/recursion/groth16"

	bls377 "github.com/consensys/gnark-crypto/ecc/bls12-377"
	"github.com/consensys/gnark/frontend"
	sw "github.com/consensys/gnark/std/algebra/native/sw_bls12377"
)

type Key = rec.VerifyingKey[sw.G1Affine, sw.G2Affine, sw.GT]

// FoldMetadata replaces K[0] with K[0] + metadata*K[2] in the Groth16 public MSM.
// The metadata is still constrained by the verifier. Only its fixed-base
// multiplication moves outside the generic emulated scalar path.
func FoldMetadata(api frontend.API, key Key, values []frontend.Variable) (Key, []frontend.Variable, error) {
	k := key.G1.K
	// A private-only commitment wire follows the public scalars. Keep it
	// at the end, and never fold a scalar referenced by its transcript.
	n := len(key.CommitmentKeys)
	if len(values) < 2 || len(k) != len(values)+1+n || n > 1 || len(key.PublicAndCommitmentCommitted) != n || (n == 1 && len(key.PublicAndCommitmentCommitted[0]) != 0) {
		return key, nil, fmt.Errorf("unsupported metadata key")
	}
	x, okX := api.Compiler().ConstantValue(k[2].X)
	y, okY := api.Compiler().ConstantValue(k[2].Y)
	if !okX || !okY {
		return key, nil, fmt.Errorf("metadata base must be fixed")
	}
	var p bls377.G1Affine
	p.X.SetBigInt(x)
	p.Y.SetBigInt(y)
	if p.IsInfinity() || !p.IsInSubGroup() {
		return key, nil, fmt.Errorf("invalid metadata base")
	}
	bits := api.ToBinary(values[1], 48)
	acc := k[0]
	for i := 0; i < len(bits); i += 2 {
		var twice, triple bls377.G1Affine
		twice.Double(&p)
		triple.Add(&twice, &p)
		a, b, c := sw.NewG1Affine(p), sw.NewG1Affine(twice), sw.NewG1Affine(triple)
		pick := func(u, v, w frontend.Variable) frontend.Variable { return api.Lookup2(bits[i], bits[i+1], 0, u, v, w) }
		acc.AddUnified(api, sw.G1Affine{X: pick(a.X, b.X, c.X), Y: pick(a.Y, b.Y, c.Y)})
		p.Double(&twice)
	}
	key.G1.K = append([]sw.G1Affine{acc, k[1]}, k[3:]...)
	return key, append([]frontend.Variable{values[0]}, values[2:]...), nil
}
