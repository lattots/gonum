package mat

import (
	"fmt"
	"math"

	"github.com/lattots/gonum/number"
)

func (m *Mat[T]) IsVector() bool {
	return m.M == 1 || m.N == 1
}

// Length calculates the Euclidean norm (length) of a column or row vector
func (m *Mat[T]) Length() float64 {
	if !m.IsVector() {
		panic("matrix math error: cannot calculate length of a non-vector matrix")
	}

	isRow := m.N == 1

	numElements := m.M + m.N - 1 // Number of elements is the larger of the one

	var sum float64
	for i := range numElements {
		var v float64
		if isRow {
			v = float64(m.Data[i*m.Stride])
		} else {
			v = float64(m.Data[i])
		}
		sum += v * v
	}

	return math.Sqrt(sum)
}

// Normalize scales a vector matrix to a length of 1.
func Normalize[T number.Float](v *Mat[T]) *Mat[T] {
	length := v.Length()
	if length == 0 {
		panic("cannot normalize a vector of length 0")
	}

	return Map(v, func(val T) T {
		return T(float64(val) / length)
	})
}

// VectorDot computes the vector dot product (returning a scalar value).
func VectorDot[T number.Num](v1, v2 *Mat[T]) T {
	if !v1.IsVector() || !v2.IsVector() {
		panic("inputs must be vectors for a vector dot product")
	}

	if v1.vecLen() != v2.vecLen() {
		panic("vector dimensions must match for a dot product")
	}

	var sum T
	for i := range v1.vecLen() {
		sum += v1.vecAt(i+1) * v2.vecAt(i+1)
	}

	return sum
}

func CrossProduct[T number.Num](v1, v2 *Mat[T]) *Mat[T] {
	if !v1.IsVector() || !v2.IsVector() || v1.vecLen() != 3 || v2.vecLen() != 3 {
		panic("cross product is only defined for 3-dimensional vectors")
	}

	a0, a1, a2 := v1.vecAt(1), v1.vecAt(2), v1.vecAt(3)
	b0, b1, b2 := v2.vecAt(1), v2.vecAt(2), v2.vecAt(3)

	return &Mat[T]{
		M:      v1.M,
		N:      v1.N,
		Stride: v1.N,
		Data: []T{
			a1*b2 - a2*b1,
			a2*b0 - a0*b2,
			a0*b1 - a1*b0,
		},
	}
}

func CosineSimilarity[T number.Num](v1, v2 *Mat[T]) float64 {
	if !v1.IsVector() || !v2.IsVector() {
		panic("inputs must be vector-shaped matrices for cosine similarity")
	}
	if len(v1.Data) != len(v2.Data) {
		panic("vector dimensions must match to calculate cosine similarity")
	}

	len1 := v1.Length()
	len2 := v2.Length()

	if len1 == 0 || len2 == 0 {
		panic("cannot calculate cosine similarity for a vector of length 0")
	}

	dotProduct := float64(VectorDot(v1, v2))

	return dotProduct / (len1 * len2)
}

// vecLen returns the number of elements in a row or column vector.
func (m *Mat[T]) vecLen() int {
	return m.M + m.N - 1
}

// vecAt returns element i of a row or column vector, respecting Stride.
// Index is 1-based.
func (m *Mat[T]) vecAt(i int) T {
	if i <= 0 || i > m.vecLen() {
		panic(fmt.Sprintf("index %d out of bounds in vecAt", i))
	}

	if m.N == 1 { // column vector: one element per row
		return m.Data[(i-1)*m.Stride]
	}
	return m.Data[i-1] // row vector: elements are contiguous
}
