package mat

import (
	"github.com/lattots/gonum/number"
)

// Add m2 to m1 and return a new result matrix. Panics if dimensions differ.
func Add[T number.Num](m1, m2 *Mat[T]) *Mat[T] {
	if m1.m != m2.m || m1.n != m2.n {
		panic(ErrShape)
	}
	res := newLike(m1)
	zipInto(res, m1, m2, addRows)
	return res
}

func addRows[T number.Num](dst, row1, row2 []T) {
	row2 = row2[:len(row1)]
	dst = dst[:len(row1)]
	for c := range row1 {
		dst[c] = row1[c] + row2[c]
	}
}

// Subtract m2 from m1 and return a new result matrix. Panics if dimensions differ.
func Sub[T number.Num](m1, m2 *Mat[T]) *Mat[T] {
	if m1.m != m2.m || m1.n != m2.n {
		panic(ErrShape)
	}
	res := newLike(m1)
	zipInto(res, m1, m2, subRows)
	return res
}

func subRows[T number.Num](dst, row1, row2 []T) {
	row2 = row2[:len(row1)]
	dst = dst[:len(row1)]
	for c := range row1 {
		dst[c] = row1[c] - row2[c]
	}
}

// SumRows collapses all rows into a single 1xN row vector.
func SumRows[T number.Num](m *Mat[T]) *Mat[T] {
	if m.m <= 0 {
		panic("mat: matrix must have at least one row to sum")
	}

	data := make([]T, m.n)
	for r := range m.m {
		rowData := m.data[r*m.stride : r*m.stride+m.n]
		dst := data[:len(rowData)]
		for c := range rowData {
			dst[c] += rowData[c]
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
	for r := range data {
		var sum T
		for _, v := range m.data[r*m.stride : r*m.stride+m.n] {
			sum += v
		}
		data[r] = sum
	}

	return &Mat[T]{
		m:      m.m,
		n:      1,
		stride: 1,
		data:   data,
	}
}

// AddRowVector adds a 1xN row vector to every row of an MxN matrix.
// Panics if the vector is not 1xN or if column counts mismatch.
func AddRowVector[T number.Num](m, row *Mat[T]) *Mat[T] {
	if row.m != 1 || row.n != m.n {
		panic(ErrShape)
	}

	data := make([]T, m.m*m.n)
	for r := range m.m {
		matRow := m.data[r*m.stride : r*m.stride+m.n]
		dst := data[r*m.n : r*m.n+m.n]
		dst = dst[:len(matRow)]
		vecRow := row.data[:len(matRow)]
		for c := range matRow {
			v1 := matRow[c]
			v2 := vecRow[c]
			dst[c] = v1 + v2
		}
	}

	return &Mat[T]{
		m:      m.m,
		n:      m.n,
		stride: m.n,
		data:   data,
	}
}

// AddColVector adds an Mx1 column vector to every column of an MxN matrix.
// Panics if the vector is not Mx1 or if row counts mismatch.
func AddColVector[T number.Num](m, col *Mat[T]) *Mat[T] {
	if col.n != 1 || col.m != m.m {
		panic(ErrShape)
	}

	data := make([]T, m.m*m.n)
	for r := range m.m {
		rowData := m.data[r*m.stride : r*m.stride+m.n]
		dst := data[r*m.n : r*m.n+m.n]
		dst = dst[:len(rowData)]
		v2 := col.data[r*col.stride]
		for c := range m.n {
			v1 := rowData[c]
			dst[c] = v1 + v2
		}
	}

	return &Mat[T]{
		m:      m.m,
		n:      m.n,
		stride: m.n,
		data:   data,
	}
}
