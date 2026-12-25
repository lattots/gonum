package mat

import (
	"github.com/lattots/gonum/number"
)

// Add m2 to m1 and return a new result matrix. Panics if dimensions differ.
func Add[T number.Num](m1, m2 *Mat[T]) *Mat[T] {
	if m1.m != m2.m || m1.n != m2.n {
		panic(ErrShape)
	}

	data := make([]T, m1.m*m1.n)
	for r := range m1.m {
		for c := range m1.n {
			v1 := m1.data[r*m1.stride+c]
			v2 := m2.data[r*m2.stride+c]
			data[r*m1.n+c] = v1 + v2
		}
	}

	return &Mat[T]{
		m:      m1.m,
		n:      m1.n,
		stride: m1.n,
		data:   data,
	}
}

// Subtract m2 from m1 and return a new result matrix. Panics if dimensions differ.
func Sub[T number.Num](m1, m2 *Mat[T]) *Mat[T] {
	if m1.m != m2.m || m1.n != m2.n {
		panic(ErrShape)
	}

	data := make([]T, m1.m*m1.n)
	for r := range m1.m {
		for c := range m1.n {
			v1 := m1.data[r*m1.stride+c]
			v2 := m2.data[r*m2.stride+c]
			data[r*m1.n+c] = v1 - v2
		}
	}

	return &Mat[T]{
		m:      m1.m,
		n:      m1.n,
		stride: m1.n,
		data:   data,
	}
}

// SumRows collapses all rows into a single 1.n row vector.
func SumRows[T number.Num](m *Mat[T]) *Mat[T] {
	if m.m <= 0 {
		panic("mat: matrix must have at least one row to sum")
	}

	data := make([]T, m.n)
	for r := 0; r < m.m; r++ {
		for c := 0; c < m.n; c++ {
			data[c] += m.data[r*m.stride+c]
		}
	}

	return &Mat[T]{
		m:      1,
		n:      m.n,
		stride: m.n,
		data:   data,
	}
}

// SumColumns collapses all columns into a single Mx1 column vector.
func SumColumns[T number.Num](m *Mat[T]) *Mat[T] {
	if m.n <= 0 {
		panic("mat: matrix must have at least one column to sum")
	}

	data := make([]T, m.m)
	for r := 0; r < m.m; r++ {
		for c := 0; c < m.n; c++ {
			data[r] += m.data[r*m.stride+c]
		}
	}

	return &Mat[T]{
		m:      m.m,
		n:      1,
		stride: 1,
		data:   data,
	}
}

// AddRowVector adds a 1.n row vector to every row of an M.n matrix.
// Panics if the vector is not 1.n or if column counts mismatch.
func AddRowVector[T number.Num](m, row *Mat[T]) *Mat[T] {
	if row.m != 1 || row.n != m.n {
		panic(ErrShape)
	}

	data := make([]T, m.m*m.n)
	for r := range m.m {
		for c := range m.n {
			v1 := m.data[r*m.stride+c]
			v2 := row.data[c]
			data[r*m.n+c] = v1 + v2
		}
	}

	return &Mat[T]{
		m:      m.m,
		n:      m.n,
		stride: m.n,
		data:   data,
	}
}

// AddColVector adds an Mx1 column vector to every column of an M.n matrix.
// Panics if the vector is not Mx1 or if row counts mismatch.
func AddColVector[T number.Num](m, col *Mat[T]) *Mat[T] {
	if col.n != 1 || col.m != m.m {
		panic(ErrShape)
	}

	data := make([]T, m.m*m.n)
	for r := range m.m {
		for c := range m.n {
			v1 := m.data[r*m.stride+c]
			v2 := col.data[r*col.stride]
			data[r*m.n+c] = v1 + v2
		}
	}

	return &Mat[T]{
		m:      m.m,
		n:      m.n,
		stride: m.n,
		data:   data,
	}
}
