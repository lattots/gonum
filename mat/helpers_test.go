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
// embedded in a larger parent padded with sentinel values, so its Stride is
// larger than N and its Data slice contains elements that are not part of
// the view.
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

	if view.Stride == view.N && rows > 1 {
		t.Fatalf("viewOf: expected a strided view, got Stride=%d N=%d", view.Stride, view.N)
	}

	return view
}

// approxEqual compares two numbers with a small absolute and relative
// tolerance. Integers compare exactly.
func approxEqual[T number.Num](a, b T) bool {
	if a == b {
		return true
	}

	fa, fb := float64(a), float64(b)
	scale := math.Max(1, math.Max(math.Abs(fa), math.Abs(fb)))

	return math.Abs(fa-fb) <= 1e-9*scale
}

// safeAt reads an element and reports whether At panicked.
func safeAt[T number.Num](m *mat.Mat[T], i, j int) (val T, ok bool) {
	defer func() {
		if r := recover(); r != nil {
			ok = false
		}
	}()

	return m.At(i, j), true
}

// assertMat checks the dimensions and every element of got using At, so
// the check respects Stride and works for views.
func assertMat[T number.Num](t *testing.T, got *mat.Mat[T], want [][]T) {
	t.Helper()

	if got == nil {
		t.Fatal("got nil matrix")
	}

	if got.M != len(want) || got.N != len(want[0]) {
		t.Fatalf("wrong dimensions: got %dx%d, want %dx%d", got.M, got.N, len(want), len(want[0]))
	}

	if got.Stride < got.N {
		t.Fatalf("invalid stride: Stride=%d < N=%d", got.Stride, got.N)
	}

	if minLen := (got.M-1)*got.Stride + got.N; len(got.Data) < minLen {
		t.Fatalf("data too short for dimensions: len(Data)=%d, need at least %d (M=%d N=%d Stride=%d)",
			len(got.Data), minLen, got.M, got.N, got.Stride)
	}

	for i := range want {
		for j := range want[i] {
			v, ok := safeAt(got, i+1, j+1)
			if !ok {
				t.Fatalf("At(%d, %d) panicked", i+1, j+1)
			}

			if !approxEqual(v, want[i][j]) {
				t.Errorf("wrong value at (%d, %d): got %v, want %v", i+1, j+1, v, want[i][j])
			}
		}
	}
}

// rowsOf reads a matrix back into a 2D slice using At.
func rowsOf[T number.Num](m *mat.Mat[T]) [][]T {
	out := make([][]T, m.M)
	for i := range out {
		out[i] = make([]T, m.N)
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
