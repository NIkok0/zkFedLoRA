package main

import (
	"zkfedlora/proof/internal/aggregation"

	"fmt"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
	"os"
	"runtime"
	"testing"
)

func TestAdaptiveCrossover(t *testing.T) {
	if os.Getenv("CROSSOVER_RUN") != "1" {
		t.Skip("opt-in compilation")
	}
	for _, out := range []int{rank, rank + 1} {
		if !validOutputRank(out) {
			continue
		}
		last := (2*inputWidth*outputWidth - 1) / (inputWidth + outputWidth + 1)
		boundary := (last - out) / rank
		for clients := max(2, boundary-1); clients <= min(maxAggregationClients, boundary+2); clients++ {
			choice, err := aggregation.Select(inputWidth, outputWidth, clients, rank, out)
			if err != nil {
				t.Fatal(err)
			}
			c, err := aggregationErrorForMode("adaptive", clients, out)
			if err != nil || c.LowRank != (choice.Mode == "low-rank") {
				t.Fatal("bad adaptive selection", err)
			}
			var counts [2]int
			for i, mode := range []string{"dense", "low-rank"} {
				c, err := aggregationErrorForMode(mode, clients, out)
				if err != nil {
					t.Fatal(err)
				}
				cs, err := frontend.Compile(curve.ScalarField(), r1cs.NewBuilder, &c)
				if err != nil {
					t.Fatal(err)
				}
				counts[i] = cs.GetNbConstraints()
				runtime.GC()
			}
			fmt.Printf("PAIR,%d,%d,%d,%d,%d,%d,%s,%d,%d\n", inputWidth, rank, out, clients, choice.Dense, choice.Gram, choice.Mode, counts[0], counts[1])
		}
	}
}
