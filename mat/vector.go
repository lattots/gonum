package mat

import (
	"math"

	"github.com/lattots/gonum/number"
)

// IsVector reports whether m has exactly one row or one column. A 1×1 matrix
// is a vector.
func (m *Mat[T]) IsVector() bool {
	return m.m == 1 || m.n == 1
}

// Norm returns the Euclidean length of the row or column vector m, computed
// without overflow or underflow for very large or small elements. It panics
// with ErrNotVector if m is not a vector.
func Norm[T number.Num](m *Mat[T]) float64 {
	if !m.IsVector() {
		panic(ErrNotVector)
	}

	isCol := m.n == 1

	numElements := m.m + m.n - 1 // Number of elements is the larger of the two

	var norm float64
	for i := range numElements {
		var v float64
		if isCol {
			v = float64(m.data[i*m.stride])
		} else {
			v = float64(m.data[i])
		}
		norm = math.Hypot(norm, v)
	}

	return norm
}

// Normalize returns the unit vector in the direction of m. It panics with
// ErrNotVector if m is not a vector and ErrVecZeroLength if m has length 0.
func Normalize[T number.Float](m *Mat[T]) *Mat[T] {
	length := Norm(m)
	if length == 0 {
		panic(ErrVecZeroLength)
	}

	return Map(m, func(val T) T {
		return T(float64(val) / length)
	})
}

// Dot returns the dot product of the vectors v1 and v2, which may be rows or
// columns. It panics with ErrNotVector if either is not a vector and ErrShape
// if their lengths differ.
func Dot[T number.Num](v1, v2 *Mat[T]) T {
	if !v1.IsVector() || !v2.IsVector() {
		panic(ErrNotVector)
	}

	if v1.vecLen() != v2.vecLen() {
		panic(ErrShape)
	}

	var sum T
	for i := range v1.vecLen() {
		sum += v1.vecAt(i+1) * v2.vecAt(i+1)
	}

	return sum
}

func dotF64[T number.Num](v1, v2 *Mat[T]) float64 {
	var sum float64
	for i := range v1.vecLen() {
		sum += float64(v1.vecAt(i+1)) * float64(v2.vecAt(i+1))
	}

	return sum
}

// Cross returns the cross product v1 × v2 of two 3-element vectors, with the
// same orientation (row or column) as v1. It panics if either is not a vector
// with 3 elements.
func Cross[T number.Num](v1, v2 *Mat[T]) *Mat[T] {
	if !v1.IsVector() || !v2.IsVector() || v1.vecLen() != 3 || v2.vecLen() != 3 {
		panic("mat: cross product is only defined for 3-dimensional vectors")
	}

	a0, a1, a2 := v1.vecAt(1), v1.vecAt(2), v1.vecAt(3)
	b0, b1, b2 := v2.vecAt(1), v2.vecAt(2), v2.vecAt(3)

	return &Mat[T]{
		m:      v1.m,
		n:      v1.n,
		stride: v1.n,
		data: []T{
			a1*b2 - a2*b1,
			a2*b0 - a0*b2,
			a0*b1 - a1*b0,
		},
	}
}

// CosineSimilarity returns the cosine of the angle between the vectors v1 and
// v2, from -1 to 1. It panics with ErrNotVector if either is not a vector,
// ErrShape if their lengths differ and ErrVecZeroLength if either has length 0.
func CosineSimilarity[T number.Num](v1, v2 *Mat[T]) float64 {
	if !v1.IsVector() || !v2.IsVector() {
		panic(ErrNotVector)
	}
	if v1.vecLen() != v2.vecLen() {
		panic(ErrShape)
	}

	len1 := Norm(v1)
	len2 := Norm(v2)

	if len1 == 0 || len2 == 0 {
		panic(ErrVecZeroLength)
	}

	dotProduct := dotF64(v1, v2)

	return dotProduct / (len1 * len2)
}

// vecLen returns the number of elements in a row or column vector.
func (m *Mat[T]) vecLen() int {
	return m.m + m.n - 1
}

// vecAt returns element i of a row or column vector, respecting stride.
// Index is 1-based.
func (m *Mat[T]) vecAt(i int) T {
	if i <= 0 || i > m.vecLen() {
		panic(ErrIndexOutOfRange)
	}

	if m.n == 1 { // column vector: one element per row
		return m.data[(i-1)*m.stride]
	}
	return m.data[i-1] // row vector: elements are contiguous
}
