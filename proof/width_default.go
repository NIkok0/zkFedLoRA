//go:build !zkfed_width8 && !zkfed_width16 && !zkfed_width32 && !zkfed_width64 && !zkfed_width512 && !zkfed_width256 && !zkfed_width128

package main

const (
	inputWidth  = 3
	outputWidth = 4
)
