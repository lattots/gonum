package mat

import (
	"fmt"
	"math"
	"math/rand/v2"
	"strings"

	"github.com/lattots/gonum/number"
)

type Mat[T number.Num] struct {
	M, N   int
	Stride int
	Data   []T
}

func New[T number.Num](data [][]T) (*Mat[T], error) {
	if len(data) == 0 || len(data[0]) == 0 {
		return nil, fmt.Errorf("can't initialize a matrix with no data")
	}

	if !isComplete(data) {
		return nil, fmt.Errorf("data must have equal number of elements in each row")
	}

	flat := flatten(data)

	m := Mat[T]{
		M:      len(data),
		N:      len(data[0]),
		Stride: len(data[0]),
		Data:   flat,
	}

	return &m, nil
}

func Zeros[T number.Num](m, n int) (*Mat[T], error) {
	if m <= 0 || n <= 0 {
		return nil, fmt.Errorf("dimensions of matrices must be above zero")
	}

	data := make([]T, m*n)

	return &Mat[T]{
		M:      m,
		N:      n,
		Stride: n,
		Data:   data,
	}, nil
}

func Ones[T number.Num](m, n int) (*Mat[T], error) {
	if m <= 0 || n <= 0 {
		return nil, fmt.Errorf("dimensions of matrices must be above zero")
	}

	data := make([]T, m*n)
	for i := range data {
		data[i] = 1
	}

	return &Mat[T]{
		M:      m,
		N:      n,
		Stride: n,
		Data:   data,
	}, nil
}

// Random creates a matrix with random values from range lo-hi.
// Pass nil for r to use a random seed.
func Random[T number.Num](m, n int, lo, hi T, r *rand.Rand) (*Mat[T], error) {
	if m <= 0 || n <= 0 {
		return nil, fmt.Errorf("dimensions of matrices must be above zero")
	}
	if lo >= hi {
		return nil, fmt.Errorf("lo must be less than hi")
	}

	// Initialize random generator when no generator is provided.
	if r == nil {
		r = rand.New(rand.NewPCG(rand.Uint64(), rand.Uint64()))
	}

	data := make([]T, m*n)
	switch any(lo).(type) {
	case float32, float64:
		flo, span := float64(lo), float64(hi)-float64(lo)
		for i := range data {
			data[i] = T(flo + span*r.Float64())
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
		M:      m,
		N:      n,
		Stride: n,
		Data:   data,
	}, nil
}

func (m *Mat[T]) index(i, j int) int {
	if i < 1 || i > m.M {
		panic("matrix: row index out of bounds")
	}
	if j < 1 || j > m.N {
		panic("matrix: column index out of bounds")
	}
	return (i-1)*m.Stride + (j - 1)
}

func (m *Mat[T]) At(i, j int) T {
	return m.Data[m.index(i, j)]
}

func (m *Mat[T]) Set(i, j int, val T) {
	m.Data[m.index(i, j)] = val
}

func Transpose[T number.Num](m *Mat[T]) *Mat[T] {
	newData := make([]T, m.M*m.N)

	// Map old indices to transposed indices in the new matrix
	for r := range m.M {
		for c := range m.N {
			oldIdx := r*m.Stride + c
			newIdx := c*m.M + r
			newData[newIdx] = m.Data[oldIdx]
		}
	}

	return &Mat[T]{
		M:      m.N,
		N:      m.M,
		Stride: m.M,
		Data:   newData,
	}
}

func T[T number.Num](m *Mat[T]) *Mat[T] {
	return Transpose(m)
}

func (m *Mat[T]) String() string {
	var sb strings.Builder

	fmt.Fprintf(&sb, "%d x %d\n", m.M, m.N)

	writeRow := func(r int) {
		row := m.Data[r*m.Stride : r*m.Stride+m.N]

		if m.N <= 3 {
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
			sb.WriteString(formatElement(row[m.N-1]))
		}

		sb.WriteByte('\n')
	}

	if m.M <= 3 {
		for r := range m.M {
			writeRow(r)
		}
	} else {
		writeRow(0)
		writeRow(1)
		sb.WriteString("...\n")
		writeRow(m.M - 1)
	}

	return sb.String()
}

// Slice creates a view of a submatrix without copying the underlying data.
// Coordinates are 1-based and inclusive.
func (m *Mat[T]) Slice(
	rowStart, rowEnd int,
	colStart, colEnd int,
) *Mat[T] {
	if rowStart < 1 || colStart < 1 {
		panic("coordinates in mat.Slice are 1-based")
	}
	if rowEnd > m.M || colEnd > m.N {
		panic("can't slice matrix past its limits")
	}
	if rowStart > rowEnd || colStart > colEnd {
		panic("start index must be less than or equal to end index")
	}

	start := (rowStart-1)*m.Stride + (colStart - 1)
	end := (rowEnd-1)*m.Stride + colEnd

	return &Mat[T]{
		M:      rowEnd - rowStart + 1,
		N:      colEnd - colStart + 1,
		Stride: m.Stride,
		Data:   m.Data[start:end:end],
	}
}

func Scale[T number.Num](m *Mat[T], scalar T) *Mat[T] {
	data := make([]T, m.M*m.N)
	for r := range m.M {
		for c := range m.N {
			data[r*m.N+c] = m.Data[r*m.Stride+c] * scalar
		}
	}

	return &Mat[T]{
		M:      m.M,
		N:      m.N,
		Stride: m.N,
		Data:   data,
	}
}

func AddScalar[T number.Num](m *Mat[T], scalar T) *Mat[T] {
	data := make([]T, m.M*m.N)
	for r := range m.M {
		for c := range m.N {
			data[r*m.N+c] = m.Data[r*m.Stride+c] + scalar
		}
	}

	return &Mat[T]{
		M:      m.M,
		N:      m.N,
		Stride: m.N,
		Data:   data,
	}
}

func Map[T number.Num](m *Mat[T], fn func(T) T) *Mat[T] {
	data := make([]T, m.M*m.N)
	for r := range m.M {
		for c := range m.N {
			data[r*m.N+c] = fn(m.Data[r*m.Stride+c])
		}
	}

	return &Mat[T]{
		M:      m.M,
		N:      m.N,
		Stride: m.N,
		Data:   data,
	}
}

// Min returns the smallest value in the matrix. NaN propagates.
func Min[T number.Num](m *Mat[T]) T {
	if len(m.Data) == 0 {
		panic("cannot find minimum of an empty matrix")
	}

	curMin := m.At(1, 1)
	if math.IsNaN(float64(curMin)) {
		return T(math.NaN())
	}

	for r := range m.M {
		for c := range m.N {
			v := m.Data[r*m.Stride+c]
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
	if len(m.Data) == 0 {
		panic("cannot find maximum of an empty matrix")
	}

	curMax := m.At(1, 1)
	if math.IsNaN(float64(curMax)) {
		return T(math.NaN())
	}

	for r := range m.M {
		for c := range m.N {
			v := m.Data[r*m.Stride+c]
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
func SliceRows[T number.Num](m *Mat[T], start, end int) *Mat[T] {
	return m.Slice(start, end, 1, m.N)
}

// GetRows creates a new matrix from the rows at specified indices in the source matrix.
// Indices are 1-based.
func GetRows[T number.Num](m *Mat[T], indices []int) *Mat[T] {
	if len(indices) == 0 {
		panic("indices slice cannot be empty")
	}

	numRows := len(indices)
	numCols := m.N
	data := make([]T, numRows*numCols)

	for i, rowIdx := range indices {
		if rowIdx <= 0 || rowIdx > m.M {
			panic(fmt.Sprintf("row index %d out of bounds [1, %d]", rowIdx, m.M))
		}

		srcStart := (rowIdx - 1) * m.Stride
		srcEnd := srcStart + numCols

		dstStart := i * numCols
		dstEnd := dstStart + numCols

		copy(data[dstStart:dstEnd], m.Data[srcStart:srcEnd])
	}

	return &Mat[T]{
		M:      numRows,
		N:      numCols,
		Stride: numCols,
		Data:   data,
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
