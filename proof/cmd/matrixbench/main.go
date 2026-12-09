package main

import (
	"flag"
	"fmt"
	"os"
	"time"

	"zkfedlora/proof/opening"
)

func main() {
	n := flag.Int("n", 8, "number of token rows")
	d := flag.Int("d", 16, "projection width")
	r := flag.Int("r", 2, "LoRA rank")
	repeats := flag.Int("repeats", 3, "measured runs per configuration, after warmup")
	shared := flag.Bool("shared-openings", false, "benchmark transparent and hidden U/V openings")
	private := flag.Bool("private-graph", false, "benchmark committed Sumcheck with hidden matrix openings")
	flag.Parse()
	if *shared && *private {
		fmt.Fprintln(os.Stderr, "choose only one benchmark mode")
		os.Exit(1)
	}
	if *private {
		results, err := opening.BenchmarkPrivate(*n, *d, *r, *repeats)
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		fmt.Println("n,d,r,graph,opening_mode,witness_ms,commit_ms,prove_ms,verify_ms,relation_bytes,opening_bytes,statement_bytes")
		for _, row := range results {
			fmt.Printf("%d,%d,%d,%s,%s,%.3f,%.3f,%.3f,%.3f,%d,%d,%d\n",
				*n, *d, *r, row.Graph, row.Mode, ms(row.Witness), ms(row.Commit),
				ms(row.Prove), ms(row.Verify), row.RelationBytes, row.OpeningBytes, row.StatementBytes)
		}
		return
	}
	if *shared {
		results, err := opening.BenchmarkSharedOpenings(*n, *d, *r, *repeats)
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		fmt.Println("n,d,r,privacy,opening_mode,commit_ms,prove_ms,verify_ms,proof_bytes,commitment_bytes")
		for _, row := range results {
			fmt.Printf("%d,%d,%d,%s,%s,%.3f,%.3f,%.3f,%d,%d\n",
				*n, *d, *r, row.Privacy, row.Mode, ms(row.Commit), ms(row.Prove),
				ms(row.Verify), row.ProofBytes, row.CommitmentBytes)
		}
		return
	}
	results, err := opening.Benchmark(*n, *d, *r, *repeats)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	fmt.Println("n,d,r,graph,opening_mode,witness_ms,commit_ms,prove_ms,verify_ms,sumcheck_bytes,opening_bytes,commitment_bytes")
	for _, row := range results {
		fmt.Printf("%d,%d,%d,%s,%s,%.3f,%.3f,%.3f,%.3f,%d,%d,%d\n",
			*n, *d, *r, row.Graph, row.OpeningMode, ms(row.Witness), ms(row.Commit),
			ms(row.Prove), ms(row.Verify), row.SumcheckBytes, row.OpeningBytes, row.CommitmentBytes)
	}
}

func ms(duration time.Duration) float64 { return float64(duration) / float64(time.Millisecond) }
