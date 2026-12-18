package mat

import (
	"fmt"

	"github.com/lattots/gonum/number"
)

// Add m2 to m1 and return a new result matrix. Panics if dimensions differ.
func Add[T number.Num](m1, m2 *Mat[T]) *Mat[T] {
	if m1.M != m2.M || m1.N != m2.N {
		panic(fmt.Sprintf("matrix math error: cannot sum matrices with different dimensions (%dx%d and %dx%d)", m1.M, m1.N, m2.M, m2.N))
	}

	data := make([]T, m1.M*m1.N)
	for r := range m1.M {
		for c := range m1.N {
			v1 := m1.Data[r*m1.Stride+c]
			v2 := m2.Data[r*m2.Stride+c]
			data[r*m1.N+c] = v1 + v2
		}
	}

	return &Mat[T]{
		M:      m1.M,
		N:      m1.N,
		Stride: m1.N,
		Data:   data,
	}
}

// Subtract m2 from m1 and return a new result matrix. Panics if dimensions differ.
func Sub[T number.Num](m1, m2 *Mat[T]) *Mat[T] {
	if m1.M != m2.M || m1.N != m2.N {
		panic(fmt.Sprintf("matrix math error: cannot subtract matrices with different dimensions (%dx%d and %dx%d)", m1.M, m1.N, m2.M, m2.N))
	}

	data := make([]T, m1.M*m1.N)
	for r := range m1.M {
		for c := range m1.N {
			v1 := m1.Data[r*m1.Stride+c]
			v2 := m2.Data[r*m2.Stride+c]
			data[r*m1.N+c] = v1 - v2
		}
	}

	return &Mat[T]{
		M:      m1.M,
		N:      m1.N,
		Stride: m1.N,
		Data:   data,
	}
}

// SumRows collapses all rows into a single 1xN row vector.
func SumRows[T number.Num](m *Mat[T]) *Mat[T] {
	if m.M <= 0 {
		panic("matrix math error: matrix must have at least one row to sum")
	}

	data := make([]T, m.N)
	for r := 0; r < m.M; r++ {
		for c := 0; c < m.N; c++ {
			data[c] += m.Data[r*m.Stride+c]
		}
	}

	return &Mat[T]{
		M:      1,
		N:      m.N,
		Stride: m.N,
		Data:   data,
	}
}

// SumColumns collapses all columns into a single Mx1 column vector.
func SumColumns[T number.Num](m *Mat[T]) *Mat[T] {
	if m.N <= 0 {
		panic("matrix math error: matrix must have at least one column to sum")
	}

	data := make([]T, m.M)
	for r := 0; r < m.M; r++ {
		for c := 0; c < m.N; c++ {
			data[r] += m.Data[r*m.Stride+c]
		}
	}

	return &Mat[T]{
		M:      m.M,
		N:      1,
		Stride: 1,
		Data:   data,
	}
}

// AddRowVector adds a 1xN row vector to every row of an MxN matrix.
// Panics if the vector is not 1xN or if column counts mismatch.
func AddRowVector[T number.Num](m, row *Mat[T]) *Mat[T] {
	if row.M != 1 || row.N != m.N {
		panic(fmt.Sprintf("matrix math error: invalid dimensions for row broadcasting (%dx%d and %dx%d)", m.M, m.N, row.M, row.N))
	}

	data := make([]T, m.M*m.N)
	for r := range m.M {
		for c := range m.N {
			v1 := m.Data[r*m.Stride+c]
			v2 := row.Data[c]
			data[r*m.N+c] = v1 + v2
		}
	}

	return &Mat[T]{
		M:      m.M,
		N:      m.N,
		Stride: m.N,
		Data:   data,
	}
}

// AddColVector adds an Mx1 column vector to every column of an MxN matrix.
// Panics if the vector is not Mx1 or if row counts mismatch.
func AddColVector[T number.Num](m, col *Mat[T]) *Mat[T] {
	if col.N != 1 || col.M != m.M {
		panic(fmt.Sprintf("matrix math error: invalid dimensions for column broadcasting (%dx%d and %dx%d)", m.M, m.N, col.M, col.N))
	}

	data := make([]T, m.M*m.N)
	for r := range m.M {
		for c := range m.N {
			v1 := m.Data[r*m.Stride+c]
			v2 := col.Data[r*col.Stride]
			data[r*m.N+c] = v1 + v2
		}
	}

	return &Mat[T]{
		M:      m.M,
		N:      m.N,
		Stride: m.N,
		Data:   data,
	}
}
