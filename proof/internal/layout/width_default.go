//go:build !zkfed_width8 && !zkfed_width16 && !zkfed_width32 && !zkfed_width64 && !zkfed_width512 && !zkfed_width256 && !zkfed_width128

package layout

const (
	InputWidth  = 3
	OutputWidth = 4
)
