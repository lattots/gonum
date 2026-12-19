package mat_test

import (
	"math"
	"testing"

	"github.com/lattots/gonum/mat"
)

func TestIsVector(t *testing.T) {
	cases := []struct {
		name string
		m    *mat.Mat[int]
		want bool
	}{
		{"row", mustNew(t, [][]int{{1, 2, 3}}), true},
		{"column", mustNew(t, [][]int{{1}, {2}, {3}}), true},
		{"single element", mustNew(t, [][]int{{1}}), true},
		{"column view", viewOf(t, [][]int{{1}, {2}, {3}}), true},
		{"2x2", mustNew(t, [][]int{{1, 2}, {3, 4}}), false},
	}

	for _, tc := range cases {
		if got := tc.m.IsVector(); got != tc.want {
			t.Errorf("%s: IsVector() = %v, want %v", tc.name, got, tc.want)
		}
	}
}

func TestVectorLength(t *testing.T) {
	cases := []struct {
		name string
		v    func(t *testing.T) *mat.Mat[float64]
		want float64
	}{
		{"column", func(t *testing.T) *mat.Mat[float64] { return mustNew(t, [][]float64{{3}, {4}}) }, 5},
		{"row", func(t *testing.T) *mat.Mat[float64] { return mustNew(t, [][]float64{{1, 2, 2}}) }, 3},
		{"negative values", func(t *testing.T) *mat.Mat[float64] { return mustNew(t, [][]float64{{-3, -4}}) }, 5},
		{"column view", func(t *testing.T) *mat.Mat[float64] { return viewOf(t, [][]float64{{3}, {4}}) }, 5},
		{"row view", func(t *testing.T) *mat.Mat[float64] { return viewOf(t, [][]float64{{1, 2, 2}}) }, 3},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var got float64
			expectNoPanic(t, "Length", func() { got = tc.v(t).Length() })
			if !approxEqual(got, tc.want) {
				t.Errorf("got %v, want %v", got, tc.want)
			}
		})
	}

	t.Run("int", func(t *testing.T) {
		if got := mustNew(t, [][]int{{3, 4}}).Length(); got != 5 {
			t.Errorf("got %v, want 5", got)
		}
	})

	t.Run("non-vector panics", func(t *testing.T) {
		m := mustNew(t, [][]float64{{1, 2}, {3, 4}})
		expectPanicErr(t, "Length of 2x2", mat.ErrNotVector, func() { m.Length() })
	})
}

func TestVectorNormalize(t *testing.T) {
	cases := []struct {
		name string
		v    func(t *testing.T) *mat.Mat[float64]
		want [][]float64
	}{
		{"row", func(t *testing.T) *mat.Mat[float64] { return mustNew(t, [][]float64{{3, 4}}) }, [][]float64{{0.6, 0.8}}},
		{"column", func(t *testing.T) *mat.Mat[float64] { return mustNew(t, [][]float64{{3}, {-4}}) }, [][]float64{{0.6}, {-0.8}}},
		{"column view", func(t *testing.T) *mat.Mat[float64] { return viewOf(t, [][]float64{{3}, {4}}) }, [][]float64{{0.6}, {0.8}}},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var got *mat.Mat[float64]
			expectNoPanic(t, "Normalize", func() { got = mat.Normalize(tc.v(t)) })
			if got == nil {
				return
			}

			assertMat(t, got, tc.want)
			if l := got.Length(); !approxEqual(l, 1) {
				t.Errorf("normalized length = %v, want 1", l)
			}
		})
	}

	t.Run("zero vector panics", func(t *testing.T) {
		v := mustNew(t, [][]float64{{0, 0}})
		expectPanicErr(t, "Normalize zero vector", mat.ErrVecZeroLength, func() { mat.Normalize(v) })
	})

	t.Run("non-vector panics", func(t *testing.T) {
		m := mustNew(t, [][]float64{{1, 2}, {3, 4}})
		expectPanicErr(t, "Normalize 2x2", mat.ErrNotVector, func() { mat.Normalize(m) })
	})
}

func TestDot(t *testing.T) {
	col := [][]float64{{1}, {2}, {3}}
	col2 := [][]float64{{4}, {-5}, {6}}
	row2 := [][]float64{{4, -5, 6}}
	const want = 12.0

	cases := []struct {
		name   string
		v1, v2 func(t *testing.T) *mat.Mat[float64]
	}{
		{
			"column . column",
			func(t *testing.T) *mat.Mat[float64] { return mustNew(t, col) },
			func(t *testing.T) *mat.Mat[float64] { return mustNew(t, col2) },
		},
		{
			"column . row",
			func(t *testing.T) *mat.Mat[float64] { return mustNew(t, col) },
			func(t *testing.T) *mat.Mat[float64] { return mustNew(t, row2) },
		},
		{
			"view . column",
			func(t *testing.T) *mat.Mat[float64] { return viewOf(t, col) },
			func(t *testing.T) *mat.Mat[float64] { return mustNew(t, col2) },
		},
		{
			"column . view",
			func(t *testing.T) *mat.Mat[float64] { return mustNew(t, col) },
			func(t *testing.T) *mat.Mat[float64] { return viewOf(t, col2) },
		},
		{
			"view . view",
			func(t *testing.T) *mat.Mat[float64] { return viewOf(t, col) },
			func(t *testing.T) *mat.Mat[float64] { return viewOf(t, col2) },
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var got float64
			expectNoPanic(t, "Dot", func() { got = mat.Dot(tc.v1(t), tc.v2(t)) })
			if !approxEqual(got, want) {
				t.Errorf("got %v, want %v", got, want)
			}
		})
	}

	t.Run("int", func(t *testing.T) {
		got := mat.Dot(mustNew(t, [][]int{{1, 2, 3}}), mustNew(t, [][]int{{4, 5, 6}}))
		if got != 32 {
			t.Errorf("got %v, want 32", got)
		}
	})

	t.Run("mismatched lengths panic", func(t *testing.T) {
		v1 := mustNew(t, [][]float64{{1}, {2}, {3}})
		v2 := mustNew(t, [][]float64{{4}, {5}, {6}, {7}})
		expectPanicErr(t, "Dot mismatch", mat.ErrShape, func() { mat.Dot(v1, v2) })
	})

	t.Run("non-vector panics", func(t *testing.T) {
		m := mustNew(t, [][]float64{{1, 2}, {3, 4}})
		v := mustNew(t, [][]float64{{1, 2, 3, 4}})
		expectPanicErr(t, "Dot 2x2", mat.ErrNotVector, func() { mat.Dot(m, v) })
		expectPanicErr(t, "Dot 2x2 second", mat.ErrNotVector, func() { mat.Dot(v, m) })
	})
}

func TestVectorCrossProduct(t *testing.T) {
	t.Run("column vectors", func(t *testing.T) {
		got := mat.CrossProduct(
			mustNew(t, [][]float64{{1}, {2}, {3}}),
			mustNew(t, [][]float64{{4}, {5}, {6}}),
		)
		assertMat(t, got, [][]float64{{-3}, {6}, {-3}})
	})

	t.Run("row vectors", func(t *testing.T) {
		got := mat.CrossProduct(
			mustNew(t, [][]int{{1, 0, 0}}),
			mustNew(t, [][]int{{0, 1, 0}}),
		)
		assertMat(t, got, [][]int{{0, 0, 1}})
	})

	t.Run("anticommutative", func(t *testing.T) {
		a := mustNew(t, [][]float64{{2}, {-1}, {5}})
		b := mustNew(t, [][]float64{{0.5}, {3}, {-2}})

		ab := rowsOf(mat.CrossProduct(a, b))
		ba := rowsOf(mat.CrossProduct(b, a))
		for i := range ab {
			if !approxEqual(ab[i][0], -ba[i][0]) {
				t.Errorf("a x b != -(b x a) at row %d: %v vs %v", i+1, ab[i][0], ba[i][0])
			}
		}
	})

	t.Run("column views", func(t *testing.T) {
		var got *mat.Mat[float64]
		expectNoPanic(t, "CrossProduct", func() {
			got = mat.CrossProduct(
				viewOf(t, [][]float64{{1}, {2}, {3}}),
				viewOf(t, [][]float64{{4}, {5}, {6}}),
			)
		})
		if got != nil {
			assertMat(t, got, [][]float64{{-3}, {6}, {-3}})
		}
	})

	t.Run("non-3D vectors panic", func(t *testing.T) {
		v2 := mustNew(t, [][]float64{{1}, {2}})
		v3 := mustNew(t, [][]float64{{1}, {2}, {3}})
		v4 := mustNew(t, [][]float64{{1}, {2}, {3}, {4}})

		expectPanic(t, "CrossProduct 2D", func() { mat.CrossProduct(v2, v2) })
		expectPanic(t, "CrossProduct 4D", func() { mat.CrossProduct(v4, v4) })
		expectPanic(t, "CrossProduct 3D x 2D", func() { mat.CrossProduct(v3, v2) })

		// A 2x2 matrix also has M+N-1 == 3, but it is not a vector.
		m := mustNew(t, [][]float64{{1, 2}, {3, 4}})
		expectPanic(t, "CrossProduct 2x2 matrix first", func() { mat.CrossProduct(m, v3) })
		expectPanic(t, "CrossProduct 2x2 matrix second", func() { mat.CrossProduct(v3, m) })
	})
}

func TestCosineSimilarity(t *testing.T) {
	v1Data := [][]float64{{1}, {2}, {3}}
	v2Data := [][]float64{{-1}, {0}, {2}}
	want := (1*-1 + 2*0 + 3*2) / (math.Sqrt(14) * math.Sqrt(5))

	t.Run("columns", func(t *testing.T) {
		got := mat.CosineSimilarity(mustNew(t, v1Data), mustNew(t, v2Data))
		if !approxEqual(got, want) {
			t.Errorf("got %v, want %v", got, want)
		}
	})

	t.Run("views", func(t *testing.T) {
		var got float64
		expectNoPanic(t, "CosineSimilarity", func() {
			got = mat.CosineSimilarity(viewOf(t, v1Data), viewOf(t, v2Data))
		})
		if !approxEqual(got, want) {
			t.Errorf("got %v, want %v", got, want)
		}
	})

	t.Run("parallel and opposite", func(t *testing.T) {
		v := mustNew(t, [][]float64{{1, 2, 3}})
		if got := mat.CosineSimilarity(v, mat.Scale(v, 2)); !approxEqual(got, 1) {
			t.Errorf("parallel: got %v, want 1", got)
		}
		if got := mat.CosineSimilarity(v, mat.Scale(v, -1)); !approxEqual(got, -1) {
			t.Errorf("opposite: got %v, want -1", got)
		}
	})

	t.Run("orthogonal", func(t *testing.T) {
		got := mat.CosineSimilarity(mustNew(t, [][]float64{{1, 0}}), mustNew(t, [][]float64{{0, 1}}))
		if !approxEqual(got, 0) {
			t.Errorf("got %v, want 0", got)
		}
	})

	t.Run("plain and view", func(t *testing.T) {
		var got float64
		expectNoPanic(t, "CosineSimilarity", func() {
			got = mat.CosineSimilarity(mustNew(t, v1Data), viewOf(t, v2Data))
		})
		if !approxEqual(got, want) {
			t.Errorf("plain, view: got %v, want %v", got, want)
		}

		expectNoPanic(t, "CosineSimilarity", func() {
			got = mat.CosineSimilarity(viewOf(t, v1Data), mustNew(t, v2Data))
		})
		if !approxEqual(got, want) {
			t.Errorf("view, plain: got %v, want %v", got, want)
		}
	})

	t.Run("row and column", func(t *testing.T) {
		row := mat.T(mustNew(t, v1Data))

		var got float64
		expectNoPanic(t, "CosineSimilarity", func() {
			got = mat.CosineSimilarity(row, mustNew(t, v2Data))
		})
		if !approxEqual(got, want) {
			t.Errorf("got %v, want %v", got, want)
		}
	})

	// The dot product of these vectors does not fit in the element type, so
	// it must be accumulated in a wider type to give the right result.
	t.Run("int8 does not overflow", func(t *testing.T) {
		v := mustNew(t, [][]int8{{100, 100}}) // v·v = 20000 > MaxInt8
		if got := mat.CosineSimilarity(v, v); !approxEqual(got, 1) {
			t.Errorf("parallel: got %v, want 1", got)
		}

		neg := mustNew(t, [][]int8{{-100, -100}})
		if got := mat.CosineSimilarity(v, neg); !approxEqual(got, -1) {
			t.Errorf("opposite: got %v, want -1", got)
		}
	})

	t.Run("int16 does not overflow", func(t *testing.T) {
		v := mustNew(t, [][]int16{{30000}, {30000}}) // v·v = 1.8e9 > MaxInt16
		if got := mat.CosineSimilarity(v, v); !approxEqual(got, 1) {
			t.Errorf("got %v, want 1", got)
		}
	})

	t.Run("int32 does not overflow", func(t *testing.T) {
		v := mustNew(t, [][]int32{{2_000_000_000, 2_000_000_000}}) // v·v = 8e18 > MaxInt32
		if got := mat.CosineSimilarity(v, v); !approxEqual(got, 1) {
			t.Errorf("got %v, want 1", got)
		}
	})

	t.Run("mismatched lengths panic", func(t *testing.T) {
		v3 := mustNew(t, [][]float64{{1}, {2}, {3}})
		v4 := mustNew(t, [][]float64{{-1}, {0}, {2}, {4}})
		expectPanicErr(t, "CosineSimilarity mismatch", mat.ErrShape, func() { mat.CosineSimilarity(v3, v4) })

		// A 2-element column view whose Data slice happens to have 3 elements.
		v2View := viewOf(t, [][]float64{{1}, {2}})
		expectPanicErr(t, "CosineSimilarity 3 vs 2-element view", mat.ErrShape, func() { mat.CosineSimilarity(v3, v2View) })
	})

	t.Run("zero vector panics", func(t *testing.T) {
		v := mustNew(t, [][]float64{{1, 2}})
		zero := mustNew(t, [][]float64{{0, 0}})
		expectPanicErr(t, "CosineSimilarity zero", mat.ErrVecZeroLength, func() { mat.CosineSimilarity(v, zero) })
	})

	t.Run("non-vector panics", func(t *testing.T) {
		m := mustNew(t, [][]float64{{1, 2}, {3, 4}})
		v := mustNew(t, [][]float64{{1, 2, 3, 4}})
		expectPanicErr(t, "CosineSimilarity 2x2", mat.ErrNotVector, func() { mat.CosineSimilarity(m, v) })
	})
}
