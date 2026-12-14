//go:build zkfed_width64 && zkfed_rank4 && zkfed_packed_statement

package main

import (
	"bytes"
	"crypto/sha256"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"testing"

	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
)

// The root uses weight 8 for each group mean.
const treeTau int64 = 302231454903657293

type treeStatement struct {
	Layer   string
	Radii   [9]int64
	Clients [64]string
	Middle  [8]string
	Final   string
}

func (s treeStatement) node(i int) aggregationErrorPlan {
	state := sha256.Sum256([]byte(fmt.Sprintf("hierarchy-pilot/v1/27500/%s/%d", s.Layer, i)))
	p := aggregationErrorPlan{Version: aggregationErrorVersion, RoundState: hexDigest(state), MaxSquaredResidual: strconv.FormatInt(s.Radii[i]*s.Radii[i], 10)}
	if i == 8 {
		if s.Layer == "v_proj" {
			p.Version = aggregationMixedRankVersion
			p.OutputRank = 5
		}
		p.CandidateDigest = s.Final
		for j, h := range s.Middle {
			p.Clients = append(p.Clients, aggregationErrorClient{uint64(j + 1), h, 8})
		}
	} else {
		p.CandidateDigest = s.Middle[i]
		for j := i * 8; j < i*8+8; j++ {
			p.Clients = append(p.Clients, aggregationErrorClient{uint64(j + 1), s.Clients[j], 1})
		}
	}
	return p
}

// The caller supplies the authorized client digests, final digest, threshold
// and setup key. Intermediate digests are shared by both levels.
func (s treeStatement) verify(vk [2]groth16.VerifyingKey, proofs [9][]byte, tau int64) error {
	var sum int64
	for _, r := range s.Radii {
		if r < 0 || r > 550000000 {
			return fmt.Errorf("invalid radius")
		}
		sum += r
	}
	if sum > 550000000 || tau < sum*sum {
		return fmt.Errorf("insufficient budget")
	}
	for i, proof := range proofs {
		c, err := s.node(i).assignment()
		if err != nil {
			return err
		}
		if err := verifyGroth16WithKey(vk[i/8], &c, proof); err != nil {
			return fmt.Errorf("node %d: %w", i, err)
		}
	}
	return nil
}

func TestHierarchyPilot(t *testing.T) {
	path := os.Getenv("TREE_FIXTURE")
	if path == "" {
		t.Skip("opt-in hierarchy pilot")
	}
	must := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	for _, layer := range []string{"out_proj", "v_proj"} {
		var data struct {
			Radii   []int64
			Clients []roundAdapter
			Middle  []roundAdapter
			Final   roundAdapter
		}
		must(readRoundJSON(filepath.Join(path, layer+".json"), 2<<20, &data))
		if len(data.Clients) != 64 || len(data.Middle) != 8 || len(data.Radii) != 9 {
			t.Fatal("bad tree shape")
		}
		var s treeStatement
		s.Layer = layer
		copy(s.Radii[:], data.Radii)
		var radius int64
		for _, r := range s.Radii {
			if r < 0 || r > 550000000 {
				t.Fatal("bad fixture radius")
			}
			radius += r
		}
		if radius > 550000000 || radius*radius > treeTau {
			t.Fatal("over budget")
		}
		out := rank
		if layer == "v_proj" {
			out = 5
		}
		for j, a := range data.Clients {
			s.Clients[j] = hexDigest(a.digest())
		}
		for j, a := range data.Middle {
			s.Middle[j] = hexDigest(a.digest())
		}
		s.Final = hexDigest(data.Final.digestAtRank(out))
		circuit, err := aggregationErrorForMode("adaptive", 8, rank)
		must(err)
		cs, err := frontend.Compile(curve.ScalarField(), r1cs.NewBuilder, &circuit)
		must(err)
		pk, vk, err := groth16.Setup(cs)
		must(err)
		keys := [2]groth16.VerifyingKey{vk, vk}
		var proofs [9][]byte
		for i := range proofs {
			if i == 8 && out != rank {
				circuit, err = aggregationErrorForMode("adaptive", 8, out)
				must(err)
				cs, err = frontend.Compile(curve.ScalarField(), r1cs.NewBuilder, &circuit)
				must(err)
				pk, keys[1], err = groth16.Setup(cs)
				must(err)
			}
			c, err := s.node(i).assignment()
			must(err)
			clients, target := data.Middle, data.Final
			if i < 8 {
				clients, target = data.Clients[i*8:i*8+8], data.Middle[i]
			}
			for j, a := range clients {
				must(fillAggregationFactors(c.Clients[j].A[:], c.Clients[j].B[:], a, rank))
			}
			must(fillAggregationFactors(c.Candidate.A, c.Candidate.B, target, len(c.Candidate.A)/outputWidth))
			w, err := frontend.NewWitness(&c, curve.ScalarField())
			must(err)
			proof, err := groth16.Prove(cs, pk, w)
			must(err)
			var buf bytes.Buffer
			_, err = proof.WriteTo(&buf)
			must(err)
			proofs[i] = buf.Bytes()
			fmt.Printf("NODE,%s,%d,%d,%d,%d,%s\n", layer, i, cs.GetNbConstraints(), buf.Len(), s.Radii[i], s.node(i).CandidateDigest)
		}
		const tau = treeTau
		must(s.verify(keys, proofs, tau))
		reject := func(err error) {
			t.Helper()
			if err == nil {
				t.Fatal("invalid tree accepted")
			}
		}
		reject(s.verify(keys, proofs, radius*radius-1))
		bad := s
		bad.Radii[0]--
		reject(bad.verify(keys, proofs, tau))
		bad = s
		bad.Middle[0] = s.Middle[1]
		reject(bad.verify(keys, proofs, tau))
		bad = s
		bad.Clients[0] = s.Clients[1]
		reject(bad.verify(keys, proofs, tau))
		bad = s
		bad.Final = s.Middle[0]
		reject(bad.verify(keys, proofs, tau))
		swapped := proofs
		swapped[1], swapped[0] = proofs[0], proofs[1]
		reject(s.verify(keys, swapped, tau))
		missing := proofs
		missing[8] = nil
		reject(s.verify(keys, missing, tau))
	}
}
