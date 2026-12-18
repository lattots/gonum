package mat_test

import (
	"math"
	"testing"

	"github.com/lattots/gonum/mat"
)

func makeDotTestData(rows, cols, seed int) [][]float64 {
	data := make([][]float64, rows)

	for i := range data {
		data[i] = make([]float64, cols)

		for j := range data[i] {
			data[i][j] = float64(((i+1)*7+(j+1)*3+seed*5)%13 - 6)
		}
	}

	return data
}

// referenceMul is a simple, unoptimized matrix multiplication implementation.
func referenceMul[T float64 | int](a, b [][]T) [][]T {
	m := len(a)
	k := len(a[0])
	n := len(b[0])

	result := make([][]T, m)

	for i := range m {
		result[i] = make([]T, n)

		for j := range n {
			for l := range k {
				result[i][j] += a[i][l] * b[l][j]
			}
		}
	}

	return result
}

var dotShapes = []struct {
	name    string
	m, k, n int
}{
	{"1x1", 1, 1, 1},
	{"small rectangular", 2, 5, 3},
	{"single row", 1, 7, 4},
	{"single column", 4, 7, 1},
	{"outer product", 5, 1, 4},
	{"below block size", 63, 65, 63},
	{"exactly block size", 64, 64, 64},
	{"just above block size", 65, 65, 65},
	{"parallel tall output at threshold", 256, 70, 40},
	{"parallel wide output", 70, 65, 256},
	{"multiple partial blocks", 130, 129, 131},
}

func TestMul(t *testing.T) {
	for _, tt := range dotShapes {
		t.Run(tt.name, func(t *testing.T) {
			aData := makeDotTestData(tt.m, tt.k, 0)
			bData := makeDotTestData(tt.k, tt.n, 1)

			got, err := mat.Mul(mustNew(t, aData), mustNew(t, bData))
			if err != nil {
				t.Fatalf("Dot returned an unexpected error: %v", err)
			}

			assertMat(t, got, referenceMul(aData, bData))
		})
	}
}

func TestMulViews(t *testing.T) {
	for _, tt := range dotShapes {
		t.Run(tt.name, func(t *testing.T) {
			aData := makeDotTestData(tt.m, tt.k, 0)
			bData := makeDotTestData(tt.k, tt.n, 1)
			want := referenceMul(aData, bData)

			var got *mat.Mat[float64]
			var err error
			expectNoPanic(t, "Mul", func() { got, err = mat.Mul(viewOf(t, aData), viewOf(t, bData)) })
			if err != nil {
				t.Fatalf("Dot returned an unexpected error: %v", err)
			}
			if got != nil {
				assertMat(t, got, want)
			}
		})
	}
}

func TestMulInt(t *testing.T) {
	a := [][]int{{1, -2, 3}, {4, 5, -6}}
	b := [][]int{{7, 8}, {-9, 10}, {11, 0}}

	got, err := mat.Mul(mustNew(t, a), mustNew(t, b))
	if err != nil {
		t.Fatalf("Dot returned an unexpected error: %v", err)
	}

	assertMat(t, got, referenceMul(a, b))
}

func TestMulDoesNotModifyInputs(t *testing.T) {
	aData := makeDotTestData(70, 70, 0)
	bData := makeDotTestData(70, 70, 1)
	a, b := mustNew(t, aData), mustNew(t, bData)

	if _, err := mat.Mul(a, b); err != nil {
		t.Fatalf("Dot returned an unexpected error: %v", err)
	}

	assertMat(t, a, aData)
	assertMat(t, b, bData)
}

// Mul must follow IEEE 754 rules: 0 * Inf and anything * NaN are NaN, so a
// zero in the left matrix must not hide an Inf or NaN in the right matrix.
func TestMulIEEESpecialValues(t *testing.T) {
	t.Run("zero times infinity", func(t *testing.T) {
		got, err := mat.Mul(
			mustNew(t, [][]float64{{0}}),
			mustNew(t, [][]float64{{math.Inf(1)}}),
		)
		if err != nil {
			t.Fatalf("Dot returned an unexpected error: %v", err)
		}

		if v := got.At(1, 1); !math.IsNaN(v) {
			t.Errorf("0 * +Inf: got %v, want NaN", v)
		}
	})

	t.Run("zero times NaN", func(t *testing.T) {
		got, err := mat.Mul(
			mustNew(t, [][]float64{{1, 0}}),
			mustNew(t, [][]float64{{2}, {math.NaN()}}),
		)
		if err != nil {
			t.Fatalf("Dot returned an unexpected error: %v", err)
		}

		if v := got.At(1, 1); !math.IsNaN(v) {
			t.Errorf("1*2 + 0*NaN: got %v, want NaN", v)
		}
	})

	t.Run("parallel path", func(t *testing.T) {
		// Large enough to use the blocked parallel algorithm. The left
		// matrix is all zeros and the right matrix has +Inf in row 1, so
		// every element of result column 1 is a sum containing 0 * Inf.
		const size = 130

		a, err := mat.Zeros[float64](size, size)
		if err != nil {
			t.Fatalf("Zeros returned an error: %v", err)
		}

		b, err := mat.Ones[float64](size, size)
		if err != nil {
			t.Fatalf("Ones returned an error: %v", err)
		}
		b.Set(1, 1, math.Inf(1))

		got, err := mat.Mul(a, b)
		if err != nil {
			t.Fatalf("Dot returned an unexpected error: %v", err)
		}

		for i := 1; i <= size; i++ {
			if v := got.At(i, 1); !math.IsNaN(v) {
				t.Fatalf("result (%d, 1): got %v, want NaN", i, v)
			}
			if v := got.At(i, 2); v != 0 {
				t.Fatalf("result (%d, 2): got %v, want 0", i, v)
			}
		}
	})
}

func TestMulDimensionMismatch(t *testing.T) {
	a := mustNew(t, makeDotTestData(2, 3, 0))
	b := mustNew(t, makeDotTestData(2, 3, 1))

	got, err := mat.Mul(a, b)
	if err == nil {
		t.Error("expected an error for mismatched dimensions (2x3 . 2x3)")
	}
	if got != nil {
		t.Error("expected a nil result on error")
	}
}

func TestMatrixMulElem(t *testing.T) {
	a := [][]int{
		{1, -2, 3},
		{4, 5, -6},
	}
	b := [][]int{
		{2, 2, 2},
		{-1, 0, 3},
	}
	want := [][]int{
		{2, -4, 6},
		{-4, 0, -18},
	}

	cases := []struct {
		name string
		m1   func(t *testing.T) *mat.Mat[int]
		m2   func(t *testing.T) *mat.Mat[int]
	}{
		{"plain * plain", func(t *testing.T) *mat.Mat[int] { return mustNew(t, a) }, func(t *testing.T) *mat.Mat[int] { return mustNew(t, b) }},
		{"view * plain", func(t *testing.T) *mat.Mat[int] { return viewOf(t, a) }, func(t *testing.T) *mat.Mat[int] { return mustNew(t, b) }},
		{"plain * view", func(t *testing.T) *mat.Mat[int] { return mustNew(t, a) }, func(t *testing.T) *mat.Mat[int] { return viewOf(t, b) }},
		{"view * view", func(t *testing.T) *mat.Mat[int] { return viewOf(t, a) }, func(t *testing.T) *mat.Mat[int] { return viewOf(t, b) }},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var got *mat.Mat[int]
			var err error
			expectNoPanic(t, "MulElem", func() { got, err = mat.MulElem(tc.m1(t), tc.m2(t)) })
			if err != nil {
				t.Fatalf("Mul returned an unexpected error: %v", err)
			}
			if got != nil {
				assertMat(t, got, want)
			}
		})
	}

	t.Run("float64", func(t *testing.T) {
		got, err := mat.MulElem(
			mustNew(t, [][]float64{{1.5, -2}, {0, 4}}),
			mustNew(t, [][]float64{{2, 3}, {7, -0.25}}),
		)
		if err != nil {
			t.Fatalf("Mul returned an unexpected error: %v", err)
		}

		assertMat(t, got, [][]float64{{3, -6}, {0, -1}})
	})

	t.Run("mismatched rows", func(t *testing.T) {
		_, err := mat.MulElem(mustNew(t, [][]int{{1, 2}}), mustNew(t, [][]int{{1, 2}, {3, 4}}))
		if err == nil {
			t.Error("expected an error for mismatched row counts")
		}
	})

	t.Run("mismatched columns", func(t *testing.T) {
		_, err := mat.MulElem(mustNew(t, [][]int{{1, 2}}), mustNew(t, [][]int{{1, 2, 3}}))
		if err == nil {
			t.Error("expected an error for mismatched column counts")
		}
	})
}
