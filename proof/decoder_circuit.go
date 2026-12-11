package main

import (
	"bytes"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math/big"

	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	nativePoseidon "github.com/consensys/gnark-crypto/ecc/bn254/fr/poseidon2"
	"github.com/consensys/gnark/frontend"
	circuitPoseidon "github.com/consensys/gnark/std/hash/poseidon2"
)

const (
	decoderTreeDepth     = 2
	decoderSlots         = 1 << decoderTreeDepth
	decoderLeafDomain    = 11
	decoderNodeDomain    = 12
	decoderPrefix        = "zkfedlora/decoder-sgd/" + statementVersion + "\x00"
	decoderStatementSize = len(decoderPrefix) + statementSize + fr.Bytes + 1
	decoderPlanSize      = fr.Bytes + 1 + contextSize + 3*32
)

type decoderStatement struct {
	Step []byte
	Root fr.Element
	Slot uint8
}

func (s decoderStatement) bytes() []byte {
	root := s.Root.Bytes()
	result := append([]byte(decoderPrefix), s.Step...)
	result = append(result, root[:]...)
	return append(result, s.Slot)
}

func (s decoderStatement) plan() []byte {
	root := s.Root.Bytes()
	result := append(append([]byte(nil), root[:]...), s.Slot)
	// Include the configuration, frozen base, and initial adapter digests;
	// the proof checks the runtime input and output digests separately.
	return append(result, s.Step[len(statementPrefix):len(statementPrefix)+contextSize+3*32]...)
}

func readDecoderStatement(path string) (decoderStatement, error) {
	var s decoderStatement
	data, err := readLimited(path, int64(decoderStatementSize))
	if err != nil {
		return s, err
	}
	if len(data) != decoderStatementSize || !bytes.HasPrefix(data, []byte(decoderPrefix)) {
		return s, fmt.Errorf("invalid decoder statement framing")
	}
	s.Step = data[len(decoderPrefix) : len(decoderPrefix)+statementSize]
	if err := validateStatement(s.Step); err != nil {
		return s, err
	}
	if err := s.Root.SetBytesCanonical(data[len(decoderPrefix)+statementSize : len(data)-1]); err != nil {
		return s, fmt.Errorf("invalid dataset root encoding")
	}
	s.Slot = data[len(data)-1]
	if s.Slot >= decoderSlots {
		return s, fmt.Errorf("invalid dataset slot")
	}
	return s, nil
}

type decoderMembership struct {
	Tokens   []int    `json:"tokens"`
	Salt     string   `json:"salt"`
	Siblings []string `json:"siblings"`
}

func readDecoderMembership(path string) (decoderMembership, error) {
	var m decoderMembership
	raw, err := readLimited(path, 2048)
	if err != nil {
		return m, err
	}
	reader := json.NewDecoder(bytes.NewReader(raw))
	reader.DisallowUnknownFields()
	if err := reader.Decode(&m); err != nil {
		return m, err
	}
	if reader.Decode(new(json.RawMessage)) != io.EOF {
		return m, fmt.Errorf("unexpected membership data")
	}
	if len(m.Tokens) != decoderTokens || len(m.Siblings) != decoderTreeDepth {
		return m, fmt.Errorf("incorrect decoder membership shape")
	}
	for _, token := range m.Tokens {
		if token < 0 || token >= decoderVocab {
			return m, fmt.Errorf("invalid token identifier")
		}
	}
	return m, nil
}

func fieldHex(value fr.Element) string {
	b := value.Bytes()
	return hex.EncodeToString(b[:])
}

func decodeField(value string) (fr.Element, error) {
	var out fr.Element
	b, err := hex.DecodeString(value)
	if err != nil || len(b) != fr.Bytes || out.SetBytesCanonical(b) != nil {
		return out, fmt.Errorf("invalid membership field")
	}
	return out, nil
}

func decoderHash(values ...fr.Element) fr.Element {
	h := nativePoseidon.NewHasher()
	h.WriteElements(values...)
	return h.SumDigest()
}

func decoderLeaf(slot int, tokens []int, salt fr.Element) fr.Element {
	values := []fr.Element{fr.NewElement(decoderLeafDomain), fr.NewElement(uint64(slot)), salt}
	for _, token := range tokens {
		values = append(values, fr.NewElement(uint64(token)))
	}
	return decoderHash(values...)
}

func decoderParent(left, right fr.Element, level int) fr.Element {
	return decoderHash(fr.NewElement(uint64(decoderNodeDomain+level)), left, right)
}

func registerDecoder(corpus [decoderSlots][decoderTokens]int, slot int) (fr.Element, decoderMembership, error) {
	var salts, leaves [decoderSlots]fr.Element
	for i, tokens := range corpus {
		for _, token := range tokens {
			if token < 0 || token >= decoderVocab {
				return fr.Element{}, decoderMembership{}, fmt.Errorf("invalid corpus token")
			}
		}
		if _, err := salts[i].SetRandom(); err != nil {
			return fr.Element{}, decoderMembership{}, err
		}
		leaves[i] = decoderLeaf(i, tokens[:], salts[i])
	}
	if slot < 0 || slot >= decoderSlots {
		return fr.Element{}, decoderMembership{}, fmt.Errorf("invalid registration slot")
	}
	parents := [2]fr.Element{decoderParent(leaves[0], leaves[1], 0), decoderParent(leaves[2], leaves[3], 0)}
	root := decoderParent(parents[0], parents[1], 1)
	m := decoderMembership{
		Tokens:   append([]int(nil), corpus[slot][:]...),
		Salt:     fieldHex(salts[slot]),
		Siblings: []string{fieldHex(leaves[slot^1]), fieldHex(parents[(slot>>1)^1])},
	}
	return root, m, nil
}

type decoderCircuit struct {
	Linked   linkedCircuit
	Root     frontend.Variable `gnark:",public"`
	Slot     frontend.Variable `gnark:",public"`
	Tokens   [decoderTokens]frontend.Variable
	LeafSalt frontend.Variable
	Siblings [decoderTreeDepth]frontend.Variable
	Trace    [decoderTraceSize]frontend.Variable
}

func (c *decoderCircuit) bindBatch(api frontend.API) error {
	hasher, err := circuitPoseidon.New(api)
	if err != nil {
		return err
	}
	hasher.Write(decoderLeafDomain, c.Slot, c.LeafSalt)
	hasher.Write(c.Tokens[:]...)
	current := hasher.Sum()
	positions := api.ToBinary(c.Slot, decoderTreeDepth)
	for level, sibling := range c.Siblings {
		left := api.Select(positions[level], sibling, current)
		right := api.Select(positions[level], current, sibling)
		hasher.Reset()
		hasher.Write(decoderNodeDomain+level, left, right)
		current = hasher.Sum()
	}
	api.AssertIsEqual(current, c.Root)
	return nil
}

func (c *decoderCircuit) Define(api frontend.API) (err error) {
	defer func() {
		if errors.Is(err, errConstraintCheckpoint) {
			err = nil
		}
	}()
	if err := c.Linked.Define(api); err != nil {
		return err
	}
	return c.defineBatchTraining(api, &c.Linked.Step)
}

func (c *decoderCircuit) defineBatchTraining(api frontend.API, step *projectionCircuit) error {
	if err := c.bindBatch(api); err != nil {
		return err
	}
	if err := checkpointConstraints(api, "merkle_membership"); err != nil {
		return err
	}
	var choices [decoderTokens][decoderVocab]frontend.Variable
	for i, token := range c.Tokens {
		sum := frontend.Variable(0)
		for j := range choices[i] {
			choices[i][j] = api.IsZero(api.Sub(token, j))
			sum = api.Add(sum, choices[i][j])
		}
		api.AssertIsEqual(sum, 1)
	}
	x := tensor{step.X[:], batch, inputWidth}
	for row := 0; row < batch; row++ {
		for col := 0; col < inputWidth; col++ {
			value := frontend.Variable(0)
			for token, chosen := range choices[row] {
				value = api.Add(value, api.Mul(chosen, tokenEmbedding(token, row, col)))
			}
			api.AssertIsEqual(x.at(row, col), value)
		}
	}
	attn, err := c.circuitAttention(api, choices)
	if err != nil {
		return err
	}
	labels := tensor{make([]frontend.Variable, 0, batch*decoderVocab), batch, decoderVocab}
	for i := 1; i < decoderTokens; i++ {
		for _, chosen := range choices[i] {
			labels.values = append(labels.values, api.Mul(scale, chosen))
		}
	}
	y := tensor{step.Y[:], batch, outputWidth}
	arithmetic := decoderArithmetic{api: api, trace: c.Trace[:]}
	gradient := arithmetic.backwards(x, y, attn, labels)
	for i, value := range gradient.values {
		api.AssertIsEqual(value, step.G[i])
	}
	if arithmetic.offset != len(c.Trace) {
		return fmt.Errorf("incorrect decoder trace size")
	}
	return nil
}

func (c *decoderCircuit) circuitAttention(api frontend.API, choices [decoderTokens][decoderVocab]frontend.Variable) (tensor, error) {
	if batch == 8 {
		return circuitFixedAttention(api, choices)
	}
	q := frontend.Variable(0)
	for i, row := range decoderAttention {
		for j, value := range row {
			q = api.Add(q, api.Mul(choices[0][i], choices[1][j], value))
		}
	}
	secondRowLast := api.Sub(scale, q)
	if batch == 2 {
		return tensor{[]frontend.Variable{scale, 0, q, secondRowLast}, batch, batch}, nil
	}

	values := make([]frontend.Variable, batch*batch)
	for i := range values {
		values[i] = 0
	}
	values[0], values[batch], values[batch+1] = scale, q, secondRowLast
	const tokenBits = 2 // decoderVocab = 4.
	const weightBits = fractionBits + 1
	prefixBits := make([]frontend.Variable, 0, batch*tokenBits)
	for row := 0; row < batch; row++ {
		prefixBits = append(prefixBits, api.ToBinary(c.Tokens[row], tokenBits)...)
		if row < 2 {
			continue
		}
		// The table depends only on the frozen model and the causal prefix.
		// Pack an entire row so the circuit selects a single value per prefix.
		table := make([]frontend.Variable, 1<<len(prefixBits))
		tokens := make([]int, row+1)
		for index := range table {
			for pos := range tokens {
				tokens[pos] = (index >> (pos * tokenBits)) & (decoderVocab - 1)
			}
			packed := new(big.Int)
			for pos, weight := range decoderAttentionRow(tokens) {
				limb := new(big.Int).Lsh(big.NewInt(weight), uint(weightBits*pos))
				packed.Or(packed, limb)
			}
			table[index] = packed
		}
		for _, bit := range prefixBits {
			for i := 0; i < len(table)/2; i++ {
				table[i] = api.Select(bit, table[2*i+1], table[2*i])
			}
			table = table[:len(table)/2]
		}
		bits := api.ToBinary(table[0], weightBits*(row+1))
		for col := 0; col <= row; col++ {
			values[row*batch+col] = api.FromBinary(bits[col*weightBits : (col+1)*weightBits]...)
		}
	}
	return tensor{values, batch, batch}, nil
}

func decoderInput(tokens []int) []int64 {
	x := make([]int64, batch*inputWidth)
	for row := 0; row < batch; row++ {
		for col := 0; col < inputWidth; col++ {
			x[row*inputWidth+col] = tokenEmbedding(tokens[row], row, col)
		}
	}
	return x
}

func decoderReference(tokens []int, y []frontend.Variable) (g, trace []frontend.Variable, err error) {
	x := constantTensor(decoderInput(tokens), batch, inputWidth)
	weights := make([]int64, batch*batch)
	for row := 0; row < batch; row++ {
		prefix := tokens[:row+1]
		if batch == 8 {
			copy(weights[row*batch:], decoderFixedAttentionRow(prefix))
		} else {
			copy(weights[row*batch:], decoderAttentionRow(prefix))
		}
	}
	attn := constantTensor(weights, batch, batch)
	labelValues := make([]int64, batch*decoderVocab)
	for i, token := range tokens[1:] {
		labelValues[i*decoderVocab+token] = scale
	}
	arithmetic := decoderArithmetic{}
	gradient := arithmetic.backwards(x, tensor{y, batch, outputWidth},
		attn, constantTensor(labelValues, batch, decoderVocab))
	return gradient.values, arithmetic.trace, arithmetic.err
}
