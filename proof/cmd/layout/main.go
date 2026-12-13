// Generates a Go build overlay without changing the checkout.
package main

import (
	"encoding/json"
	"fmt"
	"math/bits"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"zkfedlora/proof/opening"
)

func main() {
	if len(os.Args) != 3 {
		panic("usage: go run ./cmd/layout RANK TEMP_DIR (from proof/)")
	}
	r, err := strconv.Atoi(os.Args[1])
	if err != nil {
		panic(err)
	}
	l, err := opening.ChooseLayout(8, 64, r)
	if err != nil {
		panic(err)
	}
	dir, err := filepath.Abs(os.Args[2])
	if err != nil {
		panic(err)
	}
	path := filepath.Join(dir, "rank.go")
	src := fmt.Sprintf("package main\nconst rank=%d\nconst openingRows=%d\nconst bridgeRows=%d\nconst linkedChallengeVersion=%q\nvar blocks=[...]int{%s}\n", r, 1<<bits.Len(uint(r-1)), l.Blocks[0], fmt.Sprintf("layout-v1/%d/%v", r, l.Blocks), strings.ReplaceAll(strings.Trim(fmt.Sprint(l.Blocks), "[]"), " ", ","))
	if err = os.WriteFile(path, []byte(src), 0600); err != nil {
		panic(err)
	}
	original, err := filepath.Abs("rank_default.go")
	if err != nil {
		panic(err)
	}
	if err = json.NewEncoder(os.Stdout).Encode(map[string]any{"Replace": map[string]string{original: path}}); err != nil {
		panic(err)
	}
}
