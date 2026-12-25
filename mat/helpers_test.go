package mat_test

import (
	"errors"
	"math"
	"testing"

	"github.com/lattots/gonum/mat"
	"github.com/lattots/gonum/number"
)

// sentinel fills the parts of a parent matrix that lie outside a view.
// If an operation reads elements outside the view, the sentinel leaks into
// the result and the test fails.
const sentinel = 77

// mustNew creates a matrix and stops the test on failure.
func mustNew[T number.Num](t *testing.T, data [][]T) *mat.Mat[T] {
	t.Helper()

	m, err := mat.New(data)
	if err != nil {
		t.Fatalf("failed to create matrix: %v", err)
	}

	return m
}

// viewOf returns a Slice view whose logical contents equal data. The view is
// embedded in a larger parent padded with sentinel values, so its stride is
// larger than its column count and its RawData slice contains elements that
// are not part of the view.
func viewOf[T number.Num](t *testing.T, data [][]T) *mat.Mat[T] {
	t.Helper()

	rows, cols := len(data), len(data[0])

	parentData := make([][]T, rows+2)
	for i := range parentData {
		parentData[i] = make([]T, cols+2)
		for j := range parentData[i] {
			parentData[i][j] = sentinel
		}
	}

	for i := range data {
		for j := range data[i] {
			parentData[i+1][j+1] = data[i][j]
		}
	}

	parent := mustNew(t, parentData)
	view := parent.Slice(2, rows+1, 2, cols+1)

	_, n := view.Dims()
	_, stride := view.RawData()
	if stride == n && rows > 1 {
		t.Fatalf("viewOf: expected a strided view, got stride=%d n=%d", stride, n)
	}

	return view
}

// tolerance is the tolerance used to compare floating point results. It is
// absolute for values below 1 and relative above, as in mat.EqualApprox.
const tolerance = 1e-9

// approxEqual compares two scalars with the same tolerance that assertMat
// uses for matrices. Integers compare exactly.
func approxEqual[T number.Num](a, b T) bool {
	if a == b {
		return true
	}

	fa, fb := float64(a), float64(b)
	scale := math.Max(1, math.Max(math.Abs(fa), math.Abs(fb)))

	return math.Abs(fa-fb) <= tolerance*scale
}

// assertMat checks that got has the dimensions and elements of want.
// Float elements are compared with mat.EqualApprox, others with mat.Equal.
func assertMat[T number.Num](t *testing.T, got *mat.Mat[T], want [][]T) {
	t.Helper()

	assertMatEqual(t, got, mustNew(t, want))
}

// assertMatEqual checks that got is a well-formed matrix equal to want.
// Float elements are compared with mat.EqualApprox, others with mat.Equal.
func assertMatEqual[T number.Num](t *testing.T, got, want *mat.Mat[T]) {
	t.Helper()

	if got == nil {
		t.Fatal("got nil matrix")
	}

	m, n := got.Dims()
	wm, wn := want.Dims()
	if m != wm || n != wn {
		t.Fatalf("wrong dimensions: got %dx%d, want %dx%d", m, n, wm, wn)
	}

	// Check the layout before comparing, so a malformed matrix fails with a
	// clear message instead of an index panic inside mat.Equal.
	data, stride := got.RawData()
	if stride < n {
		t.Fatalf("invalid stride: stride=%d < n=%d", stride, n)
	}
	if minLen := (m-1)*stride + n; len(data) < minLen {
		t.Fatalf("data too short for dimensions: len(data)=%d, need at least %d (m=%d n=%d stride=%d)",
			len(data), minLen, m, n, stride)
	}

	if !matEqual(got, want) {
		t.Errorf("matrices differ:\ngot  %v\nwant %v", rowsOf(got), rowsOf(want))
	}
}

// matEqual compares float matrices with mat.EqualApprox and all other
// matrices with mat.Equal.
func matEqual[T number.Num](a, b *mat.Mat[T]) bool {
	switch fa := any(a).(type) {
	case *mat.Mat[float64]:
		return mat.EqualApprox(fa, any(b).(*mat.Mat[float64]), tolerance)
	case *mat.Mat[float32]:
		return mat.EqualApprox(fa, any(b).(*mat.Mat[float32]), tolerance)
	default:
		return mat.Equal(a, b)
	}
}

// rowsOf reads a matrix back into a 2D slice using At.
func rowsOf[T number.Num](m *mat.Mat[T]) [][]T {
	rows, cols := m.Dims()
	out := make([][]T, rows)
	for i := range out {
		out[i] = make([]T, cols)
		for j := range out[i] {
			out[i][j] = m.At(i+1, j+1)
		}
	}

	return out
}

// expectPanic fails the test if f does not panic.
func expectPanic(t *testing.T, name string, f func()) {
	t.Helper()

	defer func() {
		if r := recover(); r == nil {
			t.Errorf("%s: expected a panic, but none occurred", name)
		}
	}()

	f()
}

// expectPanicErr fails the test unless f panics with an error that matches
// want according to errors.Is.
func expectPanicErr(t *testing.T, name string, want error, f func()) {
	t.Helper()

	defer func() {
		r := recover()
		if r == nil {
			t.Errorf("%s: expected a panic with %v, but none occurred", name, want)
			return
		}

		err, ok := r.(error)
		if !ok || !errors.Is(err, want) {
			t.Errorf("%s: panicked with %v (%T), want %v", name, r, r, want)
		}
	}()

	f()
}

// expectNoPanic runs f and turns a panic into a test failure.
func expectNoPanic(t *testing.T, name string, f func()) {
	t.Helper()

	defer func() {
		if r := recover(); r != nil {
			t.Errorf("%s: unexpected panic: %v", name, r)
		}
	}()

	f()
}
