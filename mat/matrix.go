package mat

import (
	"fmt"
	"math"
	"strings"

	"github.com/lattots/gonum/number"
)

type Mat[T number.Num] struct {
	m, n   int
	stride int
	data   []T
}

// At returns the element at row i, column j. Indices are 1-based. At panics
// with ErrIndexOutOfRange if i or j is outside the matrix.
func (m *Mat[T]) At(i, j int) T {
	return m.data[m.index(i, j)]
}

// Set sets the element at row i, column j to val. Indices are 1-based. Set
// panics with ErrIndexOutOfRange if i or j is outside the matrix.
func (m *Mat[T]) Set(i, j int, val T) {
	m.data[m.index(i, j)] = val
}

func (m *Mat[T]) index(i, j int) int {
	if i < 1 || i > m.m {
		panic(ErrIndexOutOfRange)
	}
	if j < 1 || j > m.n {
		panic(ErrIndexOutOfRange)
	}
	return (i-1)*m.stride + (j - 1)
}

// Dims returns the number of rows and columns of m.
func (m *Mat[T]) Dims() (rows, cols int) {
	return m.m, m.n
}

// Row returns row i of m as a slice with one element per column.
// Index i is 1-based. Row panics if i is out of range.
//
// The returned slice shares its elements with m, so writing to it changes m
// and Set changes it. Its capacity equals its length, so append copies the row
// instead of overwriting other elements of m.
func (m *Mat[T]) Row(i int) []T {
	if i < 1 || i > m.m {
		panic(ErrIndexOutOfRange)
	}

	// Convert i to 0-based.
	i--

	return m.data[i*m.stride : i*m.stride+m.n : i*m.stride+m.n]
}

// RawData returns the slice backing m and its row stride. The element at
// 1-based row i, column j is data[(i-1)*stride+(j-1)]. The slice is shared
// with m, and for a view it also holds the parent's elements between rows, so
// index it with stride rather than ranging over it.
func (m *Mat[T]) RawData() (data []T, stride int) {
	return m.data, m.stride
}

// Transpose returns a new matrix that is the transpose of m.
func Transpose[T number.Num](m *Mat[T]) *Mat[T] {
	data := make([]T, m.m*m.n)

	// Map old indices to transposed indices in the new matrix
	for r := range m.m {
		rowData := m.data[r*m.stride : r*m.stride+m.n]
		for c := range rowData {
			data[c*m.m+r] = rowData[c]
		}
	}

	return &Mat[T]{
		m:      m.n,
		n:      m.m,
		stride: m.m,
		data:   data,
	}
}

// String formats m as its dimensions followed by its rows. Matrices with more
// than three rows or columns are abbreviated with "...".
func (m *Mat[T]) String() string {
	var sb strings.Builder

	fmt.Fprintf(&sb, "%d x %d\n", m.m, m.n)

	writeRow := func(r int) {
		row := m.data[r*m.stride : r*m.stride+m.n]

		if m.n <= 3 {
			for c, v := range row {
				if c > 0 {
					sb.WriteByte(' ')
				}
				sb.WriteString(formatElement(v))
			}
		} else {
			sb.WriteString(formatElement(row[0]))
			sb.WriteByte(' ')
			sb.WriteString(formatElement(row[1]))
			sb.WriteString(" ... ")
			sb.WriteString(formatElement(row[m.n-1]))
		}

		sb.WriteByte('\n')
	}

	if m.m <= 3 {
		for r := range m.m {
			writeRow(r)
		}
	} else {
		writeRow(0)
		writeRow(1)
		sb.WriteString("...\n")
		writeRow(m.m - 1)
	}

	return sb.String()
}

func formatElement[T number.Num](val T) string {
	switch v := any(val).(type) {
	case float32:
		return fmt.Sprintf("%.2f", v)
	case float64:
		return fmt.Sprintf("%.2f", v)
	default:
		return fmt.Sprintf("%v", v)
	}
}

// Slice returns a view of rows rowStart to rowEnd and columns colStart to
// colEnd of m. Indices are 1-based and both ends are inclusive, so
// m.Slice(1, 2, 1, 2) is the top-left 2×2 block. The view shares data with m:
// changes through either are visible in the other. Slice panics if a range is
// outside m or its start is after its end.
func (m *Mat[T]) Slice(
	rowStart, rowEnd int,
	colStart, colEnd int,
) *Mat[T] {
	if rowStart < 1 || colStart < 1 {
		panic("mat: coordinates in mat.Slice are 1-based")
	}
	if rowEnd > m.m || colEnd > m.n {
		panic("mat: can't slice matrix past its limits")
	}
	if rowStart > rowEnd || colStart > colEnd {
		panic("mat: start index must be less than or equal to end index")
	}

	start := (rowStart-1)*m.stride + (colStart - 1)
	end := (rowEnd-1)*m.stride + colEnd

	return &Mat[T]{
		m:      rowEnd - rowStart + 1,
		n:      colEnd - colStart + 1,
		stride: m.stride,
		data:   m.data[start:end:end],
	}
}

// Clone returns a copy of m with its own data and stride equal to its column
// count. It is safe to use on views.
func Clone[T number.Num](m *Mat[T]) *Mat[T] {
	data := make([]T, m.m*m.n)
	for r := range m.m {
		rowData := m.data[r*m.stride : r*m.stride+m.n]
		dst := data[r*m.n : r*m.n+m.n]
		copy(dst, rowData)
	}
	return &Mat[T]{
		m:      m.m,
		n:      m.n,
		stride: m.n,
		data:   data,
	}
}

// Scale returns a new matrix with every element of m multiplied by scalar.
func Scale[T number.Num](m *Mat[T], scalar T) *Mat[T] {
	res := newLike(m)
	mapInto(res, m, func(dst, src []T) {
		dst = dst[:len(src)]
		for c := range src {
			dst[c] = src[c] * scalar
		}
	})
	return res
}

// AddScalar returns a new matrix with scalar added to every element of m.
func AddScalar[T number.Num](m *Mat[T], scalar T) *Mat[T] {
	res := newLike(m)
	mapInto(res, m, func(dst, src []T) {
		dst = dst[:len(src)]
		for c := range src {
			dst[c] = src[c] + scalar
		}
	})
	return res
}

// Map returns a new matrix with fn applied to every element of m.
func Map[T number.Num](m *Mat[T], fn func(T) T) *Mat[T] {
	res := newLike(m)
	mapInto(res, m, func(dst, src []T) {
		dst = dst[:len(src)]
		for c := range src {
			dst[c] = fn(src[c])
		}
	})
	return res
}

// Min returns the smallest element of m, or NaN if any element is NaN.
func Min[T number.Num](m *Mat[T]) T {
	if len(m.data) == 0 {
		panic(ErrZeroLength)
	}

	curMin := m.At(1, 1)
	if math.IsNaN(float64(curMin)) {
		return T(math.NaN())
	}

	for r := range m.m {
		rowData := m.data[r*m.stride : r*m.stride+m.n]
		for c := range rowData {
			v := rowData[c]
			if math.IsNaN(float64(v)) {
				return T(math.NaN())
			}
			if v < curMin {
				curMin = v
			}
		}
	}

	return curMin
}

// Max returns the greatest element of m, or NaN if any element is NaN.
func Max[T number.Num](m *Mat[T]) T {
	if len(m.data) == 0 {
		panic(ErrZeroLength)
	}

	curMax := m.At(1, 1)
	if math.IsNaN(float64(curMax)) {
		return T(math.NaN())
	}

	for r := range m.m {
		rowData := m.data[r*m.stride : r*m.stride+m.n]
		for c := range rowData {
			v := rowData[c]
			if math.IsNaN(float64(v)) {
				return T(math.NaN())
			}
			if v > curMax {
				curMax = v
			}
		}
	}

	return curMax
}

// SliceRows returns a view of rows start to end of m, with all columns.
// Indices are 1-based and both ends are inclusive. The view shares data with
// m. SliceRows panics if the range is outside m or start is after end.
func (m *Mat[T]) SliceRows(start, end int) *Mat[T] {
	return m.Slice(start, end, 1, m.n)
}

// GetRows returns a new matrix made of copies of the rows of m at the given
// 1-based indices, in the order given. Indices may repeat. GetRows panics if
// indices is empty or an index is outside m.
func GetRows[T number.Num](m *Mat[T], indices []int) *Mat[T] {
	if len(indices) == 0 {
		panic("mat: indices slice cannot be empty")
	}

	numRows := len(indices)
	numCols := m.n
	data := make([]T, numRows*numCols)

	for i, rowIdx := range indices {
		if rowIdx <= 0 || rowIdx > m.m {
			panic(fmt.Sprintf("mat: row index %d out of bounds [1, %d]", rowIdx, m.m))
		}

		srcStart := (rowIdx - 1) * m.stride
		srcEnd := srcStart + numCols

		dstStart := i * numCols
		dstEnd := dstStart + numCols

		copy(data[dstStart:dstEnd], m.data[srcStart:srcEnd])
	}

	return &Mat[T]{
		m:      numRows,
		n:      numCols,
		stride: numCols,
		data:   data,
	}
}

// Equal reports whether m1 and m2 have the same shape and exactly equal
// elements. As with ==, NaN never equals anything.
func Equal[T number.Num](m1, m2 *Mat[T]) bool {
	if m1.m != m2.m || m1.n != m2.n {
		return false
	}

	for r := range m1.m {
		row1 := m1.data[r*m1.stride : r*m1.stride+m1.n]
		row2 := m2.data[r*m2.stride : r*m2.stride+m2.n]
		row2 = row2[:len(row1)]
		for c := range row1 {
			if row1[c] != row2[c] {
				return false
			}
		}
	}

	return true
}

// EqualApprox reports whether m1 and m2 have the same shape and every pair of
// corresponding elements a, b satisfies
//
//	|a-b| <= tol * max(1, |a|, |b|)
//
// so tol is an absolute tolerance for elements with magnitude below 1 and a
// relative one above it.
//
// Elements that are exactly equal always match, including infinities of the
// same sign. An infinity never matches a finite value or the opposite
// infinity, even with an infinite tol. NaN never matches anything, including
// another NaN. Matrices of different shapes are not equal.
func EqualApprox[T number.Float](m1, m2 *Mat[T], tol T) bool {
	if m1.m != m2.m || m1.n != m2.n {
		return false
	}

	tolF := float64(tol)

	for r := range m1.m {
		row1 := m1.data[r*m1.stride : r*m1.stride+m1.n]
		row2 := m2.data[r*m2.stride : r*m2.stride+m2.n]
		row2 = row2[:len(row1)]
		for c := range row1 {
			v1 := row1[c]
			v2 := row2[c]
			if !approxEqual(v1, v2, tolF) {
				return false
			}
		}
	}

	return true
}

func approxEqual[T number.Float](a, b T, tol float64) bool {
	if a == b {
		return true
	}

	fa, fb := float64(a), float64(b)

	if math.IsInf(fa, 0) || math.IsInf(fb, 0) {
		return false
	}

	scale := math.Max(1, math.Max(math.Abs(fa), math.Abs(fb)))

	return math.Abs(fa-fb) <= tol*scale
}

// newLike creates a new zeroed matrix with the same shape as m.
func newLike[T number.Num](m *Mat[T]) *Mat[T] {
	return &Mat[T]{
		m:      m.m,
		n:      m.n,
		stride: m.n,
		data:   make([]T, m.m*m.n),
	}
}
