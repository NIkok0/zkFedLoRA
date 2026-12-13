// Generates a Go build overlay without changing the checkout.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"math/bits"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"zkfedlora/proof/opening"
)

func main() {
	n := flag.Int("tokens", 8, "sequence length (power of two through 64)")
	bounded := flag.Bool("bounded", false, "limit total capacity to ordinary padding")
	flag.Parse()
	if flag.NArg() != 2 {
		panic("usage: go run ./cmd/layout [-tokens N] [-bounded] RANK TEMP_DIR (from proof/)")
	}
	r, err := strconv.Atoi(flag.Arg(0))
	if err != nil {
		panic(err)
	}
	selectLayout := opening.ChooseLayout
	if *bounded {
		selectLayout = opening.ChooseBoundedLayout
	}
	l, err := selectLayout(*n, 64, r)
	if err != nil {
		panic(err)
	}
	dir, err := filepath.Abs(flag.Arg(1))
	if err != nil {
		panic(err)
	}
	path := filepath.Join(dir, "rank.go")
	src := fmt.Sprintf("package main\nconst layoutTokens=%d\nconst rank=%d\nconst openingRows=%d\nconst bridgeRows=%d\nconst linkedChallengeVersion=%q\nvar blocks=[...]int{%s}\n", *n, r, 1<<bits.Len(uint(r-1)), l.Blocks[0], fmt.Sprintf("layout-v1/%d/%v", r, l.Blocks), strings.ReplaceAll(strings.Trim(fmt.Sprint(l.Blocks), "[]"), " ", ","))
	if err = os.WriteFile(path, []byte(src), 0600); err != nil {
		panic(err)
	}
	original, err := filepath.Abs("rank_default.go")
	if err != nil {
		panic(err)
	}
	replacements := map[string]string{original: path}
	// Replace sequence8.go under its existing build tag. The linked circuit
	// checks the compiled dimensions against the selected layout below.
	sequence, err := filepath.Abs("sequence8.go")
	if err != nil {
		panic(err)
	}
	batchPath := filepath.Join(dir, "batch.go")
	if err = os.WriteFile(batchPath, []byte(fmt.Sprintf("//go:build zkfed_sequence8\n\npackage main\nconst batch=%d\n", *n)), 0600); err != nil {
		panic(err)
	}
	replacements[sequence] = batchPath
	if err = json.NewEncoder(os.Stdout).Encode(map[string]any{"Replace": replacements}); err != nil {
		panic(err)
	}
}
