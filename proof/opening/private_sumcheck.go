package opening

import "fmt"

type committedScalar struct {
	commitment   point
	value, blind scalar
}

func (p HiddenParameters) commitScalar(value scalar) (committedScalar, error) {
	commitment, blind, err := p.CommitEvaluation(value)
	return committedScalar{commitment, value, blind}, err
}

type privateRound struct {
	coefficients    [3]point
	blindDifference scalar
	masks           [3]point
	values, blinds  [3]scalar
}

type multiplicationProof struct {
	masks     [2]point
	responses [3]scalar
}

type privateRelation struct {
	output      point
	rounds      []privateRound
	left, right point
	product     multiplicationProof
}

func scalarSum(a, b, c scalar) scalar {
	var result scalar
	result.Double(&a).Add(&result, &b).Add(&result, &c)
	return result
}

func pointSum(a, b, c point) point {
	return addPoint(addPoint(a, a), addPoint(b, c))
}

func foldPolynomial(values [3]scalar, x scalar) scalar {
	var result scalar
	result.Mul(&values[2], &x).Add(&result, &values[1])
	result.Mul(&result, &x).Add(&result, &values[0])
	return result
}

func foldCommitment(coefficients [3]point, x scalar) point {
	var square scalar
	square.Square(&x)
	return addPoint(coefficients[0], addPoint(scalePoint(coefficients[1], x), scalePoint(coefficients[2], square)))
}

func maskResponse(mask, witness, challenge scalar) scalar {
	var result scalar
	result.Mul(&witness, &challenge).Add(&result, &mask)
	return result
}

func (message privateRound) knowledgeChallenge(t *transcript) scalar {
	for _, coefficient := range message.coefficients {
		t.group("sumcheck-coefficient", coefficient)
	}
	t.field("sumcheck-blind-difference", message.blindDifference)
	for _, mask := range message.masks {
		t.group("sumcheck-mask", mask)
	}
	return t.challenge("coefficient-knowledge")
}

func (message privateRound) foldChallenge(t *transcript) scalar {
	for i := range message.values {
		t.field("sumcheck-value-response", message.values[i])
		t.field("sumcheck-blind-response", message.blinds[i])
	}
	return t.challenge("private-sumcheck-fold")
}

func (p HiddenParameters) proveRound(t *transcript, current committedScalar, polynomial [3]scalar) (privateRound, committedScalar, scalar, error) {
	var proof privateRound
	expected := scalarSum(polynomial[0], polynomial[1], polynomial[2])
	if !current.value.Equal(&expected) {
		return proof, committedScalar{}, scalar{}, fmt.Errorf("round polynomial does not match the running claim")
	}
	var blinds, valueMasks, blindMasks [3]scalar
	for i, value := range polynomial {
		coefficient, err := p.commitScalar(value)
		if err != nil {
			return proof, committedScalar{}, scalar{}, err
		}
		proof.coefficients[i], blinds[i] = coefficient.commitment, coefficient.blind
		if _, err := valueMasks[i].SetRandom(); err != nil {
			return proof, committedScalar{}, scalar{}, err
		}
		proof.masks[i], blindMasks[i], err = p.CommitEvaluation(valueMasks[i])
		if err != nil {
			return proof, committedScalar{}, scalar{}, err
		}
	}
	sum := scalarSum(blinds[0], blinds[1], blinds[2])
	proof.blindDifference.Sub(&current.blind, &sum)
	knowledge := proof.knowledgeChallenge(t)
	for i, value := range polynomial {
		proof.values[i] = maskResponse(valueMasks[i], value, knowledge)
		proof.blinds[i] = maskResponse(blindMasks[i], blinds[i], knowledge)
	}
	x := proof.foldChallenge(t)
	next := committedScalar{
		foldCommitment(proof.coefficients, x),
		foldPolynomial(polynomial, x),
		foldPolynomial(blinds, x),
	}
	return proof, next, x, nil
}

func (p HiddenParameters) verifyRound(t *transcript, current point, proof privateRound) (point, scalar, bool) {
	sum := pointSum(proof.coefficients[0], proof.coefficients[1], proof.coefficients[2])
	expected := addPoint(sum, scalePoint(p.valueBlindGenerator, proof.blindDifference))
	if !current.Equal(&expected) {
		return point{}, scalar{}, false
	}
	e := proof.knowledgeChallenge(t)
	for i, response := range proof.values {
		left := p.valueCommit(response, proof.blinds[i])
		right := addPoint(proof.masks[i], scalePoint(proof.coefficients[i], e))
		if !left.Equal(&right) {
			return point{}, scalar{}, false
		}
	}
	x := proof.foldChallenge(t)
	return foldCommitment(proof.coefficients, x), x, true
}

func (proof multiplicationProof) challenge(t *transcript, left, right, product point) scalar {
	t.group("terminal-left", left)
	t.group("terminal-right", right)
	t.group("terminal-product", product)
	for _, mask := range proof.masks {
		t.group("terminal-mask", mask)
	}
	return t.challenge("multiplication-knowledge")
}

func (p HiddenParameters) proveProduct(t *transcript, left, right, product committedScalar) (multiplicationProof, error) {
	var proof multiplicationProof
	var expected scalar
	expected.Mul(&left.value, &right.value)
	if !expected.Equal(&product.value) {
		return proof, fmt.Errorf("incorrect sumcheck terminal product")
	}
	var nonce, leftMask, productMask scalar
	for _, value := range []*scalar{&nonce, &leftMask, &productMask} {
		if _, err := value.SetRandom(); err != nil {
			return proof, err
		}
	}
	proof.masks[0] = p.valueCommit(nonce, leftMask)
	proof.masks[1] = addPoint(scalePoint(right.commitment, nonce), scalePoint(p.valueBlindGenerator, productMask))
	e := proof.challenge(t, left.commitment, right.commitment, product.commitment)
	var difference scalar
	difference.Mul(&left.value, &right.blind).Sub(&product.blind, &difference)
	proof.responses = [3]scalar{
		maskResponse(nonce, left.value, e),
		maskResponse(leftMask, left.blind, e),
		maskResponse(productMask, difference, e),
	}
	return proof, nil
}

func (p HiddenParameters) verifyProduct(t *transcript, left, right, product point, proof multiplicationProof) bool {
	e := proof.challenge(t, left, right, product)
	z, zLeft, zProduct := proof.responses[0], proof.responses[1], proof.responses[2]
	leftResponse := p.valueCommit(z, zLeft)
	leftExpected := addPoint(proof.masks[0], scalePoint(left, e))
	productResponse := addPoint(scalePoint(right, z), scalePoint(p.valueBlindGenerator, zProduct))
	productExpected := addPoint(proof.masks[1], scalePoint(product, e))
	return leftResponse.Equal(&leftExpected) && productResponse.Equal(&productExpected)
}
