//go:build zkfed_packed_statement && (zkfed_width64 || zkfed_width128 || zkfed_width256 || zkfed_width512)

package main

import (
	"fmt"
	"math/bits"
	"os"
	"path/filepath"
	"strconv"
	"testing"

	"github.com/consensys/gnark/constraint"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
)

// Extract public structural proxies before Setup. A/B count supported columns,
// not nonzero witness scalars. Repeated occurrences only contribute once to MSM.
func TestJointCost(t *testing.T) {
	folder := os.Getenv("COST_FOLDER")
	if folder == "" {
		t.Skip("offline structural scan")
	}
	n, e := strconv.Atoi(os.Getenv("SCALE_CLIENTS"))
	scaleMust(t, e)
	f, e := os.OpenFile(filepath.Join(folder, fmt.Sprintf("cost_%d_%d_%d.csv", inputWidth, rank, n)), os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	scaleMust(t, e)
	defer f.Close()
	fmt.Fprintln(f, "width,rank,clients,mode,constraints,domain,wires,a,b,k,z,committed,nnz_l,nnz_r,nnz_o,wide_rows,max_row")
	for _, mode := range []string{"dense", "shared"} {
		base, e := newAggregationErrorCircuit(n, rank)
		scaleMust(t, e)
		cs, e := frontend.Compile(curve.ScalarField(), r1cs.NewBuilder, &committedActivation{Base: base, Dense: mode == "dense", BatchFactors: true})
		scaleMust(t, e)
		wires := cs.GetNbInternalVariables() + cs.GetNbSecretVariables() + cs.GetNbPublicVariables()
		support := make([]byte, wires)
		var cols [2]int
		var nnz [3]int
		rows, wide, largest := 0, 0, 0
		it := cs.(interface{ GetR1CIterator() constraint.R1CIterator }).GetR1CIterator()
		for row := it.Next(); row != nil; row = it.Next() {
			rows++
			size := 0
			for j, expr := range [3]constraint.LinearExpression{row.L, row.R, row.O} {
				for _, term := range expr {
					if term.CoeffID() == constraint.CoeffIdZero {
						continue
					}
					size++
					nnz[j]++
					if j < 2 && support[term.VID]&(1<<j) == 0 {
						support[term.VID] |= 1 << j
						cols[j]++
					}
				}
			}
			if size > 8 {
				wide++
			}
			largest = max(largest, size)
		}
		if rows != cs.GetNbConstraints() {
			t.Fatal("incomplete R1CS scan")
		}
		dom := 1 << bits.Len(uint(rows-1))
		ci := cs.GetCommitments().(constraint.Groth16Commitments)
		committed := 0
		for _, indices := range ci.GetPrivateCommitted() {
			committed += len(indices)
		}
		k := wires - cs.GetNbPublicVariables() - committed - len(ci)
		_, e = fmt.Fprintf(f, "%d,%d,%d,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d\n", inputWidth, rank, n, mode, rows, dom, wires, cols[0], cols[1], k, dom-1, committed, nnz[0], nnz[1], nnz[2], wide, largest)
		scaleMust(t, e)
	}
}
