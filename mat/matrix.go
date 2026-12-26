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

func (m *Mat[T]) At(i, j int) T {
	return m.data[m.index(i, j)]
}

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

func (m *Mat[T]) Dims() (rows int, cols int) {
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

func (m *Mat[T]) RawData() (data []T, stride int) {
	return m.data, m.stride
}

// Transpose a matrix. Allocates a new matrix.
func Transpose[T number.Num](m *Mat[T]) *Mat[T] {
	newdata := make([]T, m.m*m.n)

	// Map old indices to transposed indices in the new matrix
	for r := range m.m {
		for c := range m.n {
			oldIdx := r*m.stride + c
			newIdx := c*m.m + r
			newdata[newIdx] = m.data[oldIdx]
		}
	}

	return &Mat[T]{
		m:      m.n,
		n:      m.m,
		stride: m.m,
		data:   newdata,
	}
}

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

// Slice creates a view of a submatrix without copying the underlying data.
// Coordinates are 1-based and inclusive.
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

func Map[T number.Num](m *Mat[T], fn func(T) T) *Mat[T] {
	data := make([]T, m.m*m.n)
	for r := range m.m {
		rowData := m.data[r*m.stride : r*m.stride+m.n]
		dst := data[r*m.n : r*m.n+m.n]
		dst = dst[:len(rowData)]
		for c := range rowData {
			dst[c] = fn(rowData[c])
		}
	}

	return &Mat[T]{
		m:      m.m,
		n:      m.n,
		stride: m.n,
		data:   data,
	}
}

// Min returns the smallest value in the matrix. NaN propagates.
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

// Max returns the greatest value in the matrix. NaN propagates.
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

// SliceRows creates a view of the rows in a submatrix without copying the underlying data.
// Coordinates are 1-based and inclusive.
func (m *Mat[T]) SliceRows(start, end int) *Mat[T] {
	return m.Slice(start, end, 1, m.n)
}

// GetRows creates a new matrix from the rows at specified indices in the source matrix.
// Indices are 1-based.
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

// Equal checks if two matrices are equal. Returns false for matrices with inconsistent shapes.
func Equal[T number.Num](m1, m2 *Mat[T]) bool {
	if m1.m != m2.m || m1.n != m2.n {
		return false
	}

	for r := range m1.m {
		m1RowData := m1.data[r*m1.stride : r*m1.stride+m1.n]
		m2RowData := m2.data[r*m2.stride : r*m2.stride+m2.n]
		for c := range m1.n {
			if m1RowData[c] != m2RowData[c] {
				return false
			}
		}
	}

	return true
}

// EqualApprox checks if two matrices are equal to within tolerance.
// Returns false for matrices with inconsistent shapes.
// Returns false if any value is negative or positive infity (math.IsInf).
func EqualApprox[T number.Float](m1, m2 *Mat[T], tol T) bool {
	if m1.m != m2.m || m1.n != m2.n {
		return false
	}

	tolF := float64(tol)

	for r := range m1.m {
		m1RowData := m1.data[r*m1.stride : r*m1.stride+m1.n]
		m2RowData := m2.data[r*m2.stride : r*m2.stride+m2.n]
		for c := range m1.n {
			v1 := m1RowData[c]
			v2 := m2RowData[c]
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
