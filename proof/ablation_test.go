//go:build linux && (zkfed_width64 || (zkfed_width128 && zkfed_rank4)) && zkfed_sequence8 && zkfed_bridge_sponge && zkfed_pack_bridge_trace && zkfed_reuse_statement && zkfed_packed_statement && (zkfed_rank4 || zkfed_rank5) && !zkfed_compact && !zkfed_layout && !zkfed_split9 && !zkfed_joint9

package main

import (
	"bytes"
	"crypto/sha256"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"syscall"
	"testing"
	"time"

	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/frontend"
	"zkfedlora/proof/opening"
)

func ablationCPU() int64 {
	var usage syscall.Rusage
	if err := syscall.Getrusage(syscall.RUSAGE_SELF, &usage); err != nil {
		panic(err)
	}
	return (usage.Utime.Nano() + usage.Stime.Nano()) / 1000
}

// TestProjectionAblation compares in-memory projection proving with fresh
// randomness. It never serializes witnesses, blinding factors or keys to stdout.
func TestProjectionAblation(t *testing.T) {
	root, work := os.Getenv("ABLATION_ROOT"), os.Getenv("ABLATION_WORK")
	if inputWidth != 64 || root == "" || work == "" {
		t.Skip("requires private projection archives")
	}
	must := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	if runtime.GOMAXPROCS(0) != 8 {
		t.Fatal("expected 8 threads")
	}
	round := 1
	compactDir := filepath.Join(root, "p24/keys4")
	if rank == 5 {
		round = 2
		compactDir = filepath.Join(root, "p23/current/keys5")
	}
	dirs := []string{filepath.Join(work, fmt.Sprintf("legacy%d", rank)), compactDir}
	var provers [2]groth16Prover
	var keys [2]groth16.VerifyingKey
	for i, dir := range dirs {
		var err error
		provers[i], err = loadGroth16Prover(dir, nil)
		must(err)
		keys[i], err = loadGroth16Key(filepath.Join(dir, "vk.bin"))
		must(err)
		cs := provers[i].cs
		if cs.GetNbPublicVariables()-1 != []int{518, 16}[i] || cs.GetNbConstraints() != map[int]int{4: 659654, 5: 693598}[rank] || cs.GetNbSecretVariables() != provers[0].cs.GetNbSecretVariables() {
			t.Fatal("incompatible setup")
		}
	}
	base, err := linkedMatrixSystem()
	must(err)
	joint, err := opening.NewJointLayout(opening.RankLayout{Tokens: batch, Width: bridgeWidth, Rank: openingRows, Blocks: []int{openingRows}})
	must(err)
	folded, err := compactParameters()
	must(err)
	bp, err := newLinkedVerificationParameters(base)
	must(err)
	jp, err := newLinkedVerificationParameters(joint)
	must(err)
	variants := []linkedVerificationParameters{bp, jp, folded, folded}
	labels := []string{"original", "joint", "fold", "compact"}
	// One warmup per mode. Williams orders balance positions and directed
	// adjacent pairs twice. Each local step sees all four rotations.
	for i := -1; i < 8; i++ {
		sample := max(i, 0)
		client, step := 7+2*(sample/2), sample%2
		folder := fmt.Sprintf("v_proj/round-%d", round)
		sub := fmt.Sprintf("client-%d/step-%d", client, step)
		msg, err := readStatement(filepath.Join(root, "p24", folder, "submissions", sub, "statement.bin"))
		must(err)
		input, err := privateAssignment(msg, filepath.Join(root, "p24/private", folder, sub, "witness.json"))
		must(err)
		id := sha256.Sum256(msg)
		for pos, offset := range []int{0, 1, 3, 2} {
			k := (offset + sample/2 + step) % 4
			p := variants[k]
			key := 0
			if k == 3 {
				key = 1
			}
			result := measureProjection(t, msg, input, p, provers[key], keys[key], k == 3)
			if i < 0 {
				continue
			}
			fmt.Printf("ROW,%d,%d,%d,%d,%d,%s,%x,%d,%d,%d,%d,%d,%d,%d,%d,%d\n",
				rank, round, client, step, pos, labels[k], id, result.matrix, result.arithmetic, result.size, result.link, result.bridge, result.groth, result.total, result.cpu, result.verify)
		}
	}
}

type projectionMeasurement struct {
	matrix, arithmetic, size                int
	link, bridge, groth, total, cpu, verify int64
}

func measureProjection(t *testing.T, msg []byte, input projectionCircuit, p linkedVerificationParameters, prover groth16Prover, vk groth16.VerifyingKey, compact bool) projectionMeasurement {
	t.Helper()
	must := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	cpu := ablationCPU()
	start := time.Now()
	b, l, err := linkedWitness(msg, input, p.matrix)
	must(err)
	linkedAt := time.Now()
	var a frontend.Circuit = &l
	var response []byte
	if compact {
		response, err = b.compactResponse(msg, p)
		must(err)
		c, err := b.verifyCompact(msg, p, response)
		must(err)
		c.Step, c.TraceSalt, c.MaskSalt, c.Mask = input, l.TraceSalt, l.MaskSalt, l.Mask
		c.DeltaY, c.DeltaX, c.RawGradA, c.RawGradB = l.DeltaY, l.DeltaX, l.RawGradA, l.RawGradB
		a = c
	}
	beforeArithmetic := time.Now()
	proof, err := prover.proveAssignment(a, nil)
	must(err)
	afterArithmetic := time.Now()
	var buf bytes.Buffer
	_, err = proof.WriteTo(&buf)
	must(err)
	b.ArithmeticProof = buf.Bytes()
	var raw []byte
	if compact {
		raw, err = b.encodeCompact(response)
		must(err)
	} else {
		raw = b.encode()
	}
	total := time.Since(start)
	spent := ablationCPU() - cpu
	verify := func(data []byte) error {
		if compact {
			return checkCompactProjection(vk, msg, data, p)
		}
		if err := validateStatement(msg); err != nil {
			return err
		}
		return checkProjectionBundle(vk, msg, data, func() (linkedVerificationParameters, error) { return p, nil })
	}
	beginVerify := time.Now()
	must(verify(raw))
	verification := time.Since(beginVerify)
	raw[len(raw)-1] ^= 1
	if verify(raw) == nil {
		t.Fatal("accepted modified arithmetic proof")
	}
	return projectionMeasurement{len(b.MatrixProof), len(b.ArithmeticProof), len(raw),
		linkedAt.Sub(start).Microseconds(), beforeArithmetic.Sub(linkedAt).Microseconds(), afterArithmetic.Sub(beforeArithmetic).Microseconds(), total.Microseconds(), spent, verification.Microseconds()}
}
