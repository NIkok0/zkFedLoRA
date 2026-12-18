package aggregation

import "github.com/consensys/gnark/frontend"

// Gram traverses the upper triangle of the concatenated rank axis in tiles.
// For off-diagonal tiles all entries contribute twice, including interactions
// with the negatively weighted candidate. gramEntry applies this factor.
// Never square or range-check a tile subtotal: cross terms can be negative.
func Gram(api frontend.API, u, v []frontend.Variable, inner, size int) frontend.Variable {
	if size < 1 || inner < 1 || len(u)%inner != 0 || len(v)%inner != 0 {
		panic("invalid Gram layout")
	}
	rows, cols := len(u)/inner, len(v)/inner
	total := frontend.Variable(0)
	for a := 0; a < inner; a += size {
		for b := a; b < inner; b += size {
			tile := frontend.Variable(0)
			for i := a; i < min(a+size, inner); i++ {
				for j := max(i, b); j < min(b+size, inner); j++ {
					tile = api.Add(tile, gramEntry(api, u, v, rows, inner, cols, i, j))
				}
			}
			total = api.Add(total, tile)
		}
	}
	return total
}

func gramEntry(api frontend.API, u, v []frontend.Variable, rows, inner, cols, i, j int) frontend.Variable {
	left, right := frontend.Variable(0), frontend.Variable(0)
	for row := range rows {
		left = api.Add(left, api.Mul(u[row*inner+i], u[row*inner+j]))
	}
	for col := range cols {
		right = api.Add(right, api.Mul(v[i*cols+col], v[j*cols+col]))
	}
	product := api.Mul(left, right)
	if i != j {
		product = api.Mul(2, product)
	}
	return product
}
