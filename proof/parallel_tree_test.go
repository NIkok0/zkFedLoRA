//go:build zkfed_width64 && (zkfed_rank4 || zkfed_rank5) && zkfed_packed_statement

package main

import (
	"bufio"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"testing"
)

// One resident circuit per process. Only accept local node basenames.
func TestParallelTreeWorker(t *testing.T) {
	shape := os.Getenv("PARALLEL_TREE_SHAPE")
	if shape == "" {
		t.Skip("offline parallel experiment")
	}
	if shape != fmt.Sprintf("%d-5", rank) && shape != fmt.Sprintf("%d-4", rank) {
		t.Fatal("invalid shape")
	}
	p, err := loadGroth16Prover("k"+shape, nil)
	if err != nil {
		t.Fatal(err)
	}
	fmt.Println("READY", runtime.NumCPU(), runtime.GOMAXPROCS(0))
	scanner := bufio.NewScanner(os.Stdin)
	for scanner.Scan() {
		id := scanner.Text()
		if id == "" || filepath.Base(id) != id {
			t.Fatal("invalid node")
		}
		if err := proveAggregationErrorWith(id+".plan", id+".private", "out/"+id+".proof", p.proveAssignment); err != nil {
			t.Fatal(err)
		}
		fmt.Println("DONE", id)
	}
	if err := scanner.Err(); err != nil {
		t.Fatal(err)
	}
}
