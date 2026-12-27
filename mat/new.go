package mat

import (
	"math"
	"math/rand/v2"

	"github.com/lattots/gonum/number"
)

// New returns a matrix with a copy of data, one inner slice per row. It
// returns ErrZeroLength if data or its first row is empty and ErrShape if the
// rows have different lengths.
func New[T number.Num](data [][]T) (*Mat[T], error) {
	if len(data) == 0 || len(data[0]) == 0 {
		return nil, ErrZeroLength
	}

	if !isComplete(data) {
		return nil, ErrShape
	}

	flat := flatten(data)

	m := Mat[T]{
		m:      len(data),
		n:      len(data[0]),
		stride: len(data[0]),
		data:   flat,
	}

	return &m, nil
}

// Zeros returns an m×n matrix of zeros. It panics with ErrZeroLength if m or
// n is less than 1.
func Zeros[T number.Num](m, n int) *Mat[T] {
	if m <= 0 || n <= 0 {
		panic(ErrZeroLength)
	}

	data := make([]T, m*n)

	return &Mat[T]{
		m:      m,
		n:      n,
		stride: n,
		data:   data,
	}
}

// Ones returns an m×n matrix of ones. It panics with ErrZeroLength if m or n
// is less than 1.
func Ones[T number.Num](m, n int) *Mat[T] {
	if m <= 0 || n <= 0 {
		panic(ErrZeroLength)
	}

	data := make([]T, m*n)
	for i := range data {
		data[i] = 1
	}

	return &Mat[T]{
		m:      m,
		n:      n,
		stride: n,
		data:   data,
	}
}

// Random returns an m×n matrix of values drawn uniformly from [lo, hi), using
// r, or a randomly seeded generator if r is nil. It panics with ErrZeroLength
// if m or n is less than 1, and if lo and hi are not finite with lo < hi.
func Random[T number.Num](m, n int, lo, hi T, r *rand.Rand) *Mat[T] {
	if m <= 0 || n <= 0 {
		panic(ErrZeroLength)
	}
	if !(lo < hi && !math.IsInf(float64(lo), 0) && !math.IsInf(float64(hi), 0)) {
		panic("mat: lo and hi must be finite with lo < hi")
	}

	// Initialize random generator when no generator is provided.
	if r == nil {
		r = rand.New(rand.NewPCG(rand.Uint64(), rand.Uint64()))
	}

	data := make([]T, m*n)
	switch any(lo).(type) {
	case float32, float64:
		flo := float64(lo)
		fhi := float64(hi)
		for i := range data {
			for {
				u := r.Float64()
				v := T(flo*(1-u) + fhi*u)
				if v < hi {
					data[i] = v
					break
				}
			}
		}
	default:
		// uint64 arithmetic wraps correctly, so even int8(-128)..127 or the full
		// int64 range work without overflow.
		span := uint64(hi) - uint64(lo)
		for i := range data {
			data[i] = lo + T(r.Uint64N(span))
		}
	}

	return &Mat[T]{
		m:      m,
		n:      n,
		stride: n,
		data:   data,
	}
}

// Identity returns the m×m identity matrix. It panics with ErrZeroLength if m
// is less than 1.
func Identity[T number.Num](m int) *Mat[T] {
	if m < 1 {
		panic(ErrZeroLength)
	}

	data := make([]T, m*m)
	for r := range m {
		for c := range m {
			if r == c {
				data[r*m+c] = 1
			}
		}
	}

	return &Mat[T]{
		m:      m,
		n:      m,
		stride: m,
		data:   data,
	}
}

// isComplete checks if all rows in the matrix have the same number of elements
func isComplete[T number.Num](data [][]T) bool {
	n := len(data[0])
	for i := range data {
		if len(data[i]) != n {
			return false
		}
	}
	return true
}

func flatten[T number.Num](data [][]T) []T {
	totalElements := 0
	for i := range len(data) {
		totalElements += len(data[i])
	}

	flat := make([]T, totalElements)

	position := 0
	for i := range len(data) {
		copy(flat[position:], data[i])
		position += len(data[i])
	}

	return flat
}
