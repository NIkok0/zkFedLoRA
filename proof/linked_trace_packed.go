package main

import (
	"fmt"
	"math/big"

	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	"github.com/consensys/gnark/frontend"
)

const (
	bridgeTraceDigitBits = valueBits + 2*fractionBits
	bridgeTraceBias      = uint64(1)<<(bridgeTraceDigitBits-1) + uint64(1)<<(2*fractionBits-1)
	bridgeTracePerLimb   = 3
)

var bridgeTraceRadix = new(big.Int).Lsh(big.NewInt(1), bridgeTraceDigitBits)

// The step constrains raw = quotient * 2^32 + remainder, with a signed
// 32-bit quotient and remainder. Adding the bias maps that interval to
// [0, 2^64). Each limb is at most 192 bits, so the encoding is injective.
// The statement binds the frozen base, X and G. Subtracting their frozen
// terms recovers DeltaY and DeltaX, and raw() constrains all padding to zero.
func circuitPackedTrace(api frontend.API, values []frontend.Variable) []frontend.Variable {
	limbs := make([]frontend.Variable, 0, (len(values)+bridgeTracePerLimb-1)/bridgeTracePerLimb)
	for start := 0; start < len(values); start += bridgeTracePerLimb {
		var limb frontend.Variable = 0
		for _, value := range values[start:min(start+bridgeTracePerLimb, len(values))] {
			limb = api.Add(api.Mul(limb, bridgeTraceRadix), api.Add(value, bridgeTraceBias))
		}
		limbs = append(limbs, limb)
	}
	return limbs
}

func nativePackedTrace(values []fr.Element) ([]fr.Element, error) {
	limbs := make([]fr.Element, 0, (len(values)+bridgeTracePerLimb-1)/bridgeTracePerLimb)
	var radix fr.Element
	radix.SetBigInt(bridgeTraceRadix)
	bias := fr.NewElement(bridgeTraceBias)
	for start := 0; start < len(values); start += bridgeTracePerLimb {
		var limb, digit fr.Element
		for _, value := range values[start:min(start+bridgeTracePerLimb, len(values))] {
			digit.Add(&value, &bias)
			if !digit.IsUint64() {
				return nil, fmt.Errorf("effective bridge trace outside the centered %d-bit rescale interval", bridgeTraceDigitBits)
			}
			limb.Mul(&limb, &radix).Add(&limb, &digit)
		}
		limbs = append(limbs, limb)
	}
	return limbs, nil
}

func nativeEffectiveTrace(c *linkedCircuit) ([4][]fr.Element, error) {
	deltaX := make([]frontend.Variable, 0, batch*inputWidth)
	for row := 0; row < batch; row++ {
		start := row * bridgeWidth
		deltaX = append(deltaX, c.DeltaX[start:start+inputWidth]...)
	}
	var relations [4][]fr.Element
	for i, values := range [4][]frontend.Variable{
		c.DeltaY[:], c.RawGradA[:], c.RawGradB[:inputWidth*rank], deltaX,
	} {
		converted, err := nativeValues(values)
		if err != nil {
			return relations, err
		}
		relations[i] = converted
	}
	base, err := nativeValues(c.Step.Base[:])
	if err != nil {
		return relations, err
	}
	x, err := nativeValues(c.Step.X[:])
	if err != nil {
		return relations, err
	}
	g, err := nativeValues(c.Step.G[:])
	if err != nil {
		return relations, err
	}
	fixedScale := fr.NewElement(scale)
	for row := 0; row < batch; row++ {
		for input := 0; input < inputWidth; input++ {
			for output := 0; output < outputWidth; output++ {
				var weight, term fr.Element
				weight.Mul(&base[input*outputWidth+output], &fixedScale)
				y := &relations[0][row*outputWidth+output]
				y.Add(y, term.Mul(&x[row*inputWidth+input], &weight))
				dx := &relations[3][row*inputWidth+input]
				dx.Add(dx, term.Mul(&g[row*outputWidth+output], &weight))
			}
		}
	}
	return relations, nil
}
