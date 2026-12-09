package main

import (
	"flag"
	"fmt"
	"os"
	"runtime"
	"time"

	"zkfedlora/proof/internal/processmetrics"
	"zkfedlora/proof/opening"
)

func main() {
	n := flag.Int("n", 8, "number of token rows")
	d := flag.Int("d", 16, "projection width")
	r := flag.Int("r", 2, "LoRA rank")
	repeats := flag.Int("repeats", 3, "measured runs per configuration, after warmup")
	shared := flag.Bool("shared-openings", false, "benchmark transparent and hidden U/V openings")
	private := flag.Bool("private-graph", false, "benchmark committed Sumcheck with hidden matrix openings")
	variant := flag.String("variant", "", "emit raw private-graph trials for dense-per-point, low-rank-per-point, or low-rank-batched")
	flag.Parse()
	if *shared && *private {
		fmt.Fprintln(os.Stderr, "choose only one benchmark mode")
		os.Exit(1)
	}
	if *variant != "" {
		if !*private {
			fmt.Fprintln(os.Stderr, "-variant requires -private-graph")
			os.Exit(1)
		}
		if err := printPrivateTrials(*n, *d, *r, *repeats, *variant); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		return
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

func printPrivateTrials(n, d, r, repetitions int, variant string) error {
	config := opening.MatrixConfig{Tokens: n, Width: d, Rank: r}
	switch variant {
	case "dense-per-point":
		config.Dense = true
	case "low-rank-per-point":
	case "low-rank-batched":
		config.BatchOpenings = true
	default:
		return fmt.Errorf("unknown private matrix variant %q", variant)
	}
	trials, err := opening.BenchmarkPrivateSamples(config, repetitions)
	if err != nil {
		return err
	}
	peakRSS, err := processmetrics.PeakRSSKiB()
	if err != nil {
		return err
	}
	fmt.Println("n,d,r,variant,trial,witness_ms,commit_ms,prove_relations_ms,prove_openings_ms,prove_ms,verify_relations_ms,verify_openings_ms,verify_ms,relation_bytes,opening_bytes,statement_bytes,output_digest,go_version,process_peak_rss_kib")
	for _, row := range trials {
		fmt.Printf("%d,%d,%d,%s,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%d,%d,%d,%x,%s,%d\n",
			n, d, r, variant, row.Trial, ms(row.Witness), ms(row.Commit), ms(row.ProveRelations), ms(row.ProveOpenings),
			ms(row.Prove), ms(row.VerifyRelations), ms(row.VerifyOpenings), ms(row.Verify),
			row.RelationBytes, row.OpeningBytes, row.StatementBytes, row.OutputDigest, runtime.Version(), peakRSS)
	}
	return nil
}
