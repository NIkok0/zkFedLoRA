// Package opening implements research benchmarks for authenticated matrix relations.
package opening

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"math/big"
	"math/bits"
	"time"

	"github.com/consensys/gnark-crypto/ecc"
	"github.com/consensys/gnark-crypto/ecc/bn254"
	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
)

type scalar = fr.Element
type point = bn254.G1Affine

type transcript [32]byte

func newTranscript(domain string) transcript {
	return sha256.Sum256([]byte("zkfedlora/matrix-bench/v1/" + domain))
}

func (t *transcript) absorb(label string, payload []byte) {
	h := sha256.New()
	h.Write(t[:])
	h.Write(binary.BigEndian.AppendUint64(nil, uint64(len(label))))
	h.Write([]byte(label))
	h.Write(binary.BigEndian.AppendUint64(nil, uint64(len(payload))))
	h.Write(payload)
	copy(t[:], h.Sum(nil))
}

func (t *transcript) integer(label string, value int) {
	t.absorb(label, binary.BigEndian.AppendUint64(nil, uint64(value)))
}

func (t *transcript) field(label string, value scalar) {
	encoded := value.Bytes()
	t.absorb(label, encoded[:])
}

func (t *transcript) group(label string, value point) {
	encoded := value.Bytes()
	t.absorb(label, encoded[:])
}

func (t *transcript) challenge(label string) scalar {
	for nonce := 0; ; nonce++ {
		trial := *t
		trial.integer("sample/"+label, nonce)
		var result scalar
		if result.SetBytesCanonical(trial[:]) == nil && !result.IsZero() {
			t.field("challenge/"+label, result)
			return result
		}
	}
}

func (t *transcript) coordinates(label string, dimension int) []scalar {
	result := make([]scalar, dimension)
	for i := range result {
		result[i] = t.challenge(label)
	}
	return result
}

func weights(coordinates []scalar) []scalar {
	result := []scalar{fr.One()}
	for _, r := range coordinates {
		one := fr.One()
		var complement scalar
		complement.Sub(&one, &r)
		next := make([]scalar, 2*len(result))
		for i, previous := range result {
			next[i].Mul(&previous, &complement)
			next[i+len(result)].Mul(&previous, &r)
		}
		result = next
	}
	return result
}

func inner(a, b []scalar) scalar {
	var result, product scalar
	for i := range a {
		result.Add(&result, product.Mul(&a[i], &b[i]))
	}
	return result
}

func scalePoint(p point, coefficient scalar) point {
	var result point
	result.ScalarMultiplication(&p, coefficient.BigInt(new(big.Int)))
	return result
}

func addPoint(a, b point) point {
	var result point
	result.Add(&a, &b)
	return result
}

func msm(bases []point, coefficients []scalar) point {
	var result point
	if _, err := result.MultiExp(bases, coefficients, ecc.MultiExpConfig{NbTasks: 1}); err != nil {
		panic(err) // All callers supply identically sized protocol vectors.
	}
	return result
}

type basis struct {
	g []point
	q point
}

func newBasis(size int) (basis, error) {
	dst := []byte("zkfedlora-mle-ipa-bn254g1-v1")
	q, err := bn254.HashToG1([]byte("inner-product"), dst)
	if err != nil {
		return basis{}, err
	}
	g := make([]point, size)
	for i := range g {
		message := binary.BigEndian.AppendUint64([]byte("vector"), uint64(i))
		g[i], err = bn254.HashToG1(message, dst)
		if err != nil {
			return basis{}, err
		}
	}
	return basis{g, q}, nil
}

type claim struct {
	at     []scalar
	result scalar
}

type ipaRound struct {
	l, r point
}

type ipaProof struct {
	rounds []ipaRound
	final  scalar
}

func (p ipaProof) bytes() int {
	return len(p.rounds)*2*bn254.SizeOfG1AffineCompressed + fr.Bytes
}

// Bind all evaluations before combining them with powers of rho. The same
// commitment is opened against each public multilinear evaluation vector.
func reduceOpenings(context transcript, commitment point, size int, claims []claim) (transcript, []scalar, scalar, error) {
	t := newTranscript("ipa")
	t.absorb("graph", context[:])
	t.group("commitment", commitment)
	t.integer("size", size)
	t.integer("claims", len(claims))
	if len(claims) == 0 {
		return t, nil, scalar{}, fmt.Errorf("no opening claims")
	}
	for _, q := range claims {
		if len(q.at) != bits.Len(uint(size))-1 {
			return t, nil, scalar{}, fmt.Errorf("invalid opening dimension")
		}
		for _, coordinate := range q.at {
			t.field("point", coordinate)
		}
		t.field("evaluation", q.result)
	}
	rho := t.challenge("batch")
	vector := make([]scalar, size)
	var value, product scalar
	coefficient := fr.One()
	for _, q := range claims {
		for i, weight := range weights(q.at) {
			vector[i].Add(&vector[i], product.Mul(&coefficient, &weight))
		}
		value.Add(&value, product.Mul(&coefficient, &q.result))
		coefficient.Mul(&coefficient, &rho)
	}
	return t, vector, value, nil
}

func ipaChallenge(t *transcript, round ipaRound) (x, inverse scalar) {
	t.group("L", round.l)
	t.group("R", round.r)
	x = t.challenge("fold")
	inverse.Inverse(&x)
	return x, inverse
}

func foldScalars(a []scalar, left, right scalar) []scalar {
	half := len(a) / 2
	result := make([]scalar, half)
	var product scalar
	for i := range result {
		result[i].Add(result[i].Mul(&a[i], &left), product.Mul(&a[half+i], &right))
	}
	return result
}

func foldPoints(g []point, left, right scalar) []point {
	half := len(g) / 2
	result := make([]point, half)
	var leftInt, rightInt big.Int
	left.BigInt(&leftInt)
	right.BigInt(&rightInt)
	for i := range result {
		// Both scalars are transcript challenges shared across the entire round.
		var folded bn254.G1Jac
		folded.JointScalarMultiplication(&g[i], &g[half+i], &leftInt, &rightInt)
		result[i].FromJacobian(&folded)
	}
	return result
}

func (p basis) open(context transcript, commitment point, a []scalar, claims []claim) (ipaProof, error) {
	t, b, value, err := reduceOpenings(context, commitment, len(a), claims)
	if err != nil {
		return ipaProof{}, err
	}
	actual := inner(a, b)
	if !value.Equal(&actual) {
		return ipaProof{}, fmt.Errorf("opening claims do not match the witness")
	}
	return p.proveLinear(t, a, b, nil), nil
}

// The caller must bind the commitment, public vector and evaluation to t.
func (p basis) proveLinear(t transcript, a, b []scalar, profile *OpeningProfile) ipaProof {
	g := p.g[:len(a)]
	proof := ipaProof{}
	var start time.Time
	if profile != nil {
		start = time.Now()
	}
	for len(a) > 1 {
		half := len(a) / 2
		al, ar := a[:half], a[half:]
		bl, br := b[:half], b[half:]
		round := ipaRound{
			addPoint(msm(g[half:], al), scalePoint(p.q, inner(al, br))),
			addPoint(msm(g[:half], ar), scalePoint(p.q, inner(ar, bl))),
		}
		if profile != nil {
			lap(&start, &profile.IPACrossTerms)
		}
		proof.rounds = append(proof.rounds, round)
		x, inverse := ipaChallenge(&t, round)
		a = foldScalars(a, x, inverse)
		b = foldScalars(b, inverse, x)
		if profile != nil {
			lap(&start, &profile.IPAScalarFold)
		}
		g = foldPoints(g, inverse, x)
		if profile != nil {
			lap(&start, &profile.IPAGeneratorFold)
		}
	}
	proof.final = a[0]
	return proof
}

func (p basis) verify(context transcript, commitment point, size int, claims []claim, proof ipaProof) bool {
	t, b, value, err := reduceOpenings(context, commitment, size, claims)
	if err != nil {
		return false
	}
	return p.verifyLinear(t, commitment, b, value, proof)
}

func (p basis) verifyLinear(t transcript, commitment point, b []scalar, value scalar, proof ipaProof) bool {
	size := len(b)
	if len(proof.rounds) != bits.Len(uint(size))-1 || !validPoint(commitment) {
		return false
	}
	acc := addPoint(commitment, scalePoint(p.q, value))
	factors := []scalar{fr.One()}
	for _, round := range proof.rounds {
		if !validPoint(round.l) || !validPoint(round.r) {
			return false
		}
		x, inverse := ipaChallenge(&t, round)
		var left, right scalar
		left.Square(&x)
		right.Square(&inverse)
		acc = addPoint(acc, addPoint(scalePoint(round.l, left), scalePoint(round.r, right)))
		b = foldScalars(b, inverse, x)
		next := make([]scalar, 2*len(factors))
		for i, factor := range factors {
			next[2*i].Mul(&factor, &inverse)
			next[2*i+1].Mul(&factor, &x)
		}
		factors = next
	}
	for i := range factors {
		factors[i].Mul(&factors[i], &proof.final)
	}
	var finalValue scalar
	finalValue.Mul(&proof.final, &b[0])
	expected := addPoint(msm(p.g[:size], factors), scalePoint(p.q, finalValue))
	return acc.Equal(&expected)
}

func validPoint(value point) bool {
	return value.IsOnCurve() && value.IsInSubGroup()
}
