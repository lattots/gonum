package mat_test

import (
	"testing"

	"github.com/lattots/gonum/mat"
)

// matrixMaker builds a matrix with the given contents, either as a plain
// matrix or as a strided view.
type matrixMaker[T float64 | int] struct {
	name string
	make func(t *testing.T, data [][]T) *mat.Mat[T]
}

func makers[T float64 | int]() []matrixMaker[T] {
	return []matrixMaker[T]{
		{"plain", func(t *testing.T, d [][]T) *mat.Mat[T] { return mustNew(t, d) }},
		{"view", func(t *testing.T, d [][]T) *mat.Mat[T] { return viewOf(t, d) }},
	}
}

func TestMatrixSum(t *testing.T) {
	a := [][]float64{{1.1, 2.2, 3.3}, {4.4, 5.5, 6.6}}
	b := [][]float64{{0.1, -1.2, 2.3}, {-8.4, 4.5, 5.6}}
	want := [][]float64{{1.2, 1.0, 5.6}, {-4.0, 10.0, 12.2}}

	for _, ma := range makers[float64]() {
		for _, mb := range makers[float64]() {
			t.Run(ma.name+" + "+mb.name, func(t *testing.T) {
				var got *mat.Mat[float64]
				expectNoPanic(t, "Sum", func() { got = mat.Sum(ma.make(t, a), mb.make(t, b)) })
				if got != nil {
					assertMat(t, got, want)
				}
			})
		}
	}

	t.Run("mismatched dimensions panic", func(t *testing.T) {
		m1 := mustNew(t, [][]float64{{1, 2}})
		expectPanic(t, "Sum rows", func() { mat.Sum(m1, mustNew(t, [][]float64{{1, 2}, {3, 4}})) })
		expectPanic(t, "Sum columns", func() { mat.Sum(m1, mustNew(t, [][]float64{{1, 2, 3}})) })
	})
}

func TestMatrixSubtract(t *testing.T) {
	a := [][]float64{{1.1, 2.2, 3.3}, {4.4, 5.5, 6.6}}
	b := [][]float64{{0.1, 1.2, 5.3}, {3.4, 4.5, 9.6}}
	want := [][]float64{{1.0, 1.0, -2.0}, {1.0, 1.0, -3.0}}

	for _, ma := range makers[float64]() {
		for _, mb := range makers[float64]() {
			t.Run(ma.name+" - "+mb.name, func(t *testing.T) {
				var got *mat.Mat[float64]
				expectNoPanic(t, "Subtract", func() { got = mat.Subtract(ma.make(t, a), mb.make(t, b)) })
				if got != nil {
					assertMat(t, got, want)
				}
			})
		}
	}

	t.Run("mismatched dimensions panic", func(t *testing.T) {
		m1 := mustNew(t, [][]float64{{1, 2}})
		expectPanic(t, "Subtract rows", func() { mat.Subtract(m1, mustNew(t, [][]float64{{1, 2}, {3, 4}})) })
		expectPanic(t, "Subtract columns", func() { mat.Subtract(m1, mustNew(t, [][]float64{{1, 2, 3}})) })
	})
}

func TestMatrixSumRows(t *testing.T) {
	cases := []struct {
		name string
		in   [][]int
		want [][]int
	}{
		{"4x3", [][]int{{1, 1, 1}, {2, 2, 2}, {3, 3, 3}, {4, -4, 4}}, [][]int{{10, 2, 10}}},
		{"single row", [][]int{{1, 2, 3}}, [][]int{{1, 2, 3}}},
		{"single column", [][]int{{1}, {2}, {3}}, [][]int{{6}}},
	}

	for _, tc := range cases {
		for _, mk := range makers[int]() {
			t.Run(tc.name+"/"+mk.name, func(t *testing.T) {
				var got *mat.Mat[int]
				expectNoPanic(t, "SumRows", func() { got = mat.SumRows(mk.make(t, tc.in)) })
				if got != nil {
					assertMat(t, got, tc.want)
				}
			})
		}
	}
}

func TestMatrixSumColumns(t *testing.T) {
	cases := []struct {
		name string
		in   [][]int
		want [][]int
	}{
		{"4x3", [][]int{{1, 1, 1}, {2, 2, 2}, {3, 3, 3}, {4, -4, 4}}, [][]int{{3}, {6}, {9}, {4}}},
		{"single row", [][]int{{1, 2, 3}}, [][]int{{6}}},
		{"single column", [][]int{{1}, {2}, {3}}, [][]int{{1}, {2}, {3}}},
	}

	for _, tc := range cases {
		for _, mk := range makers[int]() {
			t.Run(tc.name+"/"+mk.name, func(t *testing.T) {
				var got *mat.Mat[int]
				expectNoPanic(t, "SumColumns", func() { got = mat.SumColumns(mk.make(t, tc.in)) })
				if got != nil {
					assertMat(t, got, tc.want)
				}
			})
		}
	}
}

func TestMatrixAddRowVector(t *testing.T) {
	m := [][]float64{{1, 2, 3}, {4, 5, 6}}
	row := [][]float64{{0.5, -1, 1.5}}
	want := [][]float64{{1.5, 1, 4.5}, {4.5, 4, 7.5}}

	for _, mm := range makers[float64]() {
		for _, mr := range makers[float64]() {
			t.Run(mm.name+" matrix, "+mr.name+" row", func(t *testing.T) {
				var got *mat.Mat[float64]
				expectNoPanic(t, "AddRowVector", func() { got = mat.AddRowVector(mm.make(t, m), mr.make(t, row)) })
				if got != nil {
					assertMat(t, got, want)
				}
			})
		}
	}

	t.Run("invalid shapes panic", func(t *testing.T) {
		base := mustNew(t, m)
		expectPanic(t, "wrong column count", func() { mat.AddRowVector(base, mustNew(t, [][]float64{{1, 2}})) })
		expectPanic(t, "more than one row", func() { mat.AddRowVector(base, mustNew(t, m)) })
		expectPanic(t, "column vector", func() { mat.AddRowVector(base, mustNew(t, [][]float64{{1}, {2}})) })
	})
}

func TestMatrixAddColVector(t *testing.T) {
	m := [][]float64{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}
	col := [][]float64{{10}, {-20}, {30}}
	want := [][]float64{{11, 12, 13}, {-16, -15, -14}, {37, 38, 39}}

	for _, mm := range makers[float64]() {
		for _, mc := range makers[float64]() {
			t.Run(mm.name+" matrix, "+mc.name+" column", func(t *testing.T) {
				var got *mat.Mat[float64]
				expectNoPanic(t, "AddColVector", func() { got = mat.AddColVector(mm.make(t, m), mc.make(t, col)) })
				if got != nil {
					assertMat(t, got, want)
				}
			})
		}
	}

	t.Run("invalid shapes panic", func(t *testing.T) {
		base := mustNew(t, m)
		expectPanic(t, "wrong row count", func() { mat.AddColVector(base, mustNew(t, [][]float64{{1}, {2}})) })
		expectPanic(t, "more than one column", func() { mat.AddColVector(base, mustNew(t, m)) })
		expectPanic(t, "row vector", func() { mat.AddColVector(base, mustNew(t, [][]float64{{1, 2, 3}})) })
	})
}
