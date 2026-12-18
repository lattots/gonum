package mat_test

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/lattots/gonum/mat"
	"github.com/lattots/gonum/number"
)

func TestNew(t *testing.T) {
	t.Run("valid float matrix", func(t *testing.T) {
		m := mustNew(t, [][]float64{
			{1.1, 2.2, 3.3},
			{4.4, 5.5, 6.6},
		})

		if m.Stride != m.N {
			t.Errorf("new matrix should be compact: Stride=%d, N=%d", m.Stride, m.N)
		}

		assertMat(t, m, [][]float64{
			{1.1, 2.2, 3.3},
			{4.4, 5.5, 6.6},
		})
	})

	t.Run("valid integer matrix", func(t *testing.T) {
		m := mustNew(t, [][]int{{1, 2}, {3, 4}})
		assertMat(t, m, [][]int{{1, 2}, {3, 4}})
	})

	t.Run("copies input", func(t *testing.T) {
		src := [][]int{{1, 2}, {3, 4}}
		m := mustNew(t, src)

		src[0][0] = 99

		if m.At(1, 1) != 1 {
			t.Errorf("modifying the source slice changed the matrix: got %v, want 1", m.At(1, 1))
		}
	})

	errorCases := []struct {
		name string
		data [][]float64
	}{
		{"nil", nil},
		{"no rows", [][]float64{}},
		{"empty first row", [][]float64{{}, {1}}},
		{"all rows empty", [][]float64{{}, {}}},
		{"shorter second row", [][]float64{{1.1, 2.2, 3.3}, {4.4, 5.5}}},
		{"longer second row", [][]float64{{1}, {2, 3}}},
	}

	for _, tc := range errorCases {
		t.Run("error/"+tc.name, func(t *testing.T) {
			if _, err := mat.New(tc.data); err == nil {
				t.Errorf("expected an error for %s data", tc.name)
			}
		})
	}
}

func TestZerosOnesRandomDimensions(t *testing.T) {
	invalid := []struct{ m, n int }{
		{0, 3}, {3, 0}, {0, 0}, {-1, 2}, {2, -1},
	}

	for _, d := range invalid {
		if _, err := mat.Zeros[int](d.m, d.n); err == nil {
			t.Errorf("Zeros(%d, %d): expected an error", d.m, d.n)
		}
		if _, err := mat.Ones[int](d.m, d.n); err == nil {
			t.Errorf("Ones(%d, %d): expected an error", d.m, d.n)
		}
		if _, err := mat.Random(d.m, d.n, -1.0, 1, nil); err == nil {
			t.Errorf("Random(%d, %d): expected an error", d.m, d.n)
		}
	}
}

func TestZeros(t *testing.T) {
	m, err := mat.Zeros[int](3, 5)
	if err != nil {
		t.Fatalf("Zeros returned an error: %v", err)
	}

	assertMat(t, m, [][]int{
		{0, 0, 0, 0, 0},
		{0, 0, 0, 0, 0},
		{0, 0, 0, 0, 0},
	})
}

func TestOnes(t *testing.T) {
	m, err := mat.Ones[float32](2, 3)
	if err != nil {
		t.Fatalf("Ones returned an error: %v", err)
	}

	assertMat(t, m, [][]float32{
		{1, 1, 1},
		{1, 1, 1},
	})
}

func TestRandom(t *testing.T) {
	t.Run("float64 shape and range", func(t *testing.T) {
		m, err := mat.Random(10, 20, -3.0, 5.0, nil)
		if err != nil {
			t.Fatalf("Random returned an error: %v", err)
		}

		if m.M != 10 || m.N != 20 || m.Stride != 20 || len(m.Data) != 200 {
			t.Fatalf("wrong shape: M=%d N=%d Stride=%d len=%d", m.M, m.N, m.Stride, len(m.Data))
		}

		assertInRange(t, m, -3, 5)
		assertSpread(t, m, -3, 5)
	})

	t.Run("float32 shape and range", func(t *testing.T) {
		m, err := mat.Random[float32](10, 10, -1, 1, nil)
		if err != nil {
			t.Fatalf("Random returned an error: %v", err)
		}

		assertInRange(t, m, -1, 1)
		assertSpread(t, m, -1, 1)
	})

	t.Run("int covers every value in range", func(t *testing.T) {
		// 600 rolls of a six-sided die. The chance of missing a face is
		// about 6 * (5/6)^600, which is negligible.
		m, err := mat.Random(20, 30, 1, 7, nil)
		if err != nil {
			t.Fatalf("Random returned an error: %v", err)
		}

		assertInRange(t, m, 1, 7)

		seen := map[int]bool{}
		for _, v := range m.Data {
			seen[v] = true
		}
		for v := 1; v < 7; v++ {
			if !seen[v] {
				t.Errorf("value %d never generated in 600 draws from [1, 7)", v)
			}
		}
	})

	t.Run("int negative range", func(t *testing.T) {
		m, err := mat.Random(10, 10, -50, -10, nil)
		if err != nil {
			t.Fatalf("Random returned an error: %v", err)
		}

		assertInRange(t, m, -50, -10)
		assertSpread(t, m, -50, -10)
	})

	t.Run("int span of one", func(t *testing.T) {
		m, err := mat.Random(3, 3, 5, 6, nil)
		if err != nil {
			t.Fatalf("Random returned an error: %v", err)
		}

		assertMat(t, m, [][]int{{5, 5, 5}, {5, 5, 5}, {5, 5, 5}})
	})

	t.Run("int8 full range does not overflow", func(t *testing.T) {
		// hi - lo = 255 does not fit in an int8.
		m, err := mat.Random[int8](20, 20, math.MinInt8, math.MaxInt8, nil)
		if err != nil {
			t.Fatalf("Random returned an error: %v", err)
		}

		assertInRange(t, m, math.MinInt8, math.MaxInt8)
		assertSpread(t, m, math.MinInt8, math.MaxInt8)
	})

	t.Run("int64 full range does not overflow", func(t *testing.T) {
		m, err := mat.Random[int64](10, 10, math.MinInt64, math.MaxInt64, nil)
		if err != nil {
			t.Fatalf("Random returned an error: %v", err)
		}

		assertInRange(t, m, math.MinInt64, math.MaxInt64)
		assertSpread(t, m, math.MinInt64, math.MaxInt64)
	})

	t.Run("same seed gives same values", func(t *testing.T) {
		a, err := mat.Random(4, 5, -1.0, 1.0, rand.New(rand.NewPCG(1, 2)))
		if err != nil {
			t.Fatalf("Random returned an error: %v", err)
		}

		b, err := mat.Random(4, 5, -1.0, 1.0, rand.New(rand.NewPCG(1, 2)))
		if err != nil {
			t.Fatalf("Random returned an error: %v", err)
		}

		assertMat(t, b, rowsOf(a))
	})

	t.Run("different seeds give different values", func(t *testing.T) {
		a, err := mat.Random(4, 5, -1.0, 1.0, rand.New(rand.NewPCG(1, 2)))
		if err != nil {
			t.Fatalf("Random returned an error: %v", err)
		}

		b, err := mat.Random(4, 5, -1.0, 1.0, rand.New(rand.NewPCG(3, 4)))
		if err != nil {
			t.Fatalf("Random returned an error: %v", err)
		}

		if slices.Equal(a.Data, b.Data) {
			t.Error("different seeds produced identical matrices")
		}
	})

	t.Run("nil generator is randomly seeded", func(t *testing.T) {
		a, err := mat.Random(4, 5, -1.0, 1.0, nil)
		if err != nil {
			t.Fatalf("Random returned an error: %v", err)
		}

		b, err := mat.Random(4, 5, -1.0, 1.0, nil)
		if err != nil {
			t.Fatalf("Random returned an error: %v", err)
		}

		if slices.Equal(a.Data, b.Data) {
			t.Error("two calls with a nil generator produced identical matrices")
		}
	})
}

// assertInRange checks that every element of m lies in [lo, hi).
func assertInRange[T number.Num](t *testing.T, m *mat.Mat[T], lo, hi T) {
	t.Helper()

	for i := 1; i <= m.M; i++ {
		for j := 1; j <= m.N; j++ {
			if v := m.At(i, j); v < lo || v >= hi {
				t.Errorf("value at (%d, %d) out of range [%v, %v): %v", i, j, lo, hi, v)
			}
		}
	}
}

// assertSpread checks that m has values in both the lower and upper half of
// [lo, hi). This catches a generator that ignores lo or hi, or that always
// returns the same value.
func assertSpread[T number.Num](t *testing.T, m *mat.Mat[T], lo, hi T) {
	t.Helper()

	mid := float64(lo)/2 + float64(hi)/2

	var below, above bool
	for i := 1; i <= m.M; i++ {
		for j := 1; j <= m.N; j++ {
			if float64(m.At(i, j)) < mid {
				below = true
			} else {
				above = true
			}
		}
	}

	if !below || !above {
		t.Errorf("values not spread over [%v, %v): below midpoint=%v, above midpoint=%v", lo, hi, below, above)
	}
}

func TestAtSet(t *testing.T) {
	m := mustNew(t, [][]int{
		{1, 2, 3},
		{4, 5, 6},
	})

	if got := m.At(1, 1); got != 1 {
		t.Errorf("At(1, 1): got %v, want 1", got)
	}
	if got := m.At(2, 1); got != 4 {
		t.Errorf("At(2, 1): got %v, want 4", got)
	}
	if got := m.At(2, 3); got != 6 {
		t.Errorf("At(2, 3): got %v, want 6", got)
	}

	m.Set(1, 3, 30)
	m.Set(2, 2, 50)

	assertMat(t, m, [][]int{
		{1, 2, 30},
		{4, 50, 6},
	})

	outOfBounds := []struct{ i, j int }{
		{0, 1}, {1, 0}, {3, 1}, {1, 4}, {-1, 1}, {1, -1},
	}

	for _, idx := range outOfBounds {
		expectPanic(t, "At out of bounds", func() { m.At(idx.i, idx.j) })
		expectPanic(t, "Set out of bounds", func() { m.Set(idx.i, idx.j, 0) })
	}
}

func TestSlice(t *testing.T) {
	newParent := func(t *testing.T) *mat.Mat[int] {
		return mustNew(t, [][]int{
			{1, 2, 3, 4},
			{5, 6, 7, 8},
			{9, 10, 11, 12},
		})
	}

	t.Run("values", func(t *testing.T) {
		m := newParent(t)

		assertMat(t, m.Slice(1, 2, 2, 3), [][]int{{2, 3}, {6, 7}})
		assertMat(t, m.Slice(2, 3, 3, 4), [][]int{{7, 8}, {11, 12}})
		assertMat(t, m.Slice(1, 3, 1, 4), rowsOf(m))
		assertMat(t, m.Slice(2, 2, 2, 2), [][]int{{6}})
		assertMat(t, m.Slice(1, 3, 2, 2), [][]int{{2}, {6}, {10}})
		assertMat(t, m.Slice(3, 3, 1, 4), [][]int{{9, 10, 11, 12}})
	})

	t.Run("write through view", func(t *testing.T) {
		m := newParent(t)
		v := m.Slice(2, 3, 2, 3)

		v.Set(1, 1, 99)
		if got := m.At(2, 2); got != 99 {
			t.Errorf("write through view not visible in parent: got %v, want 99", got)
		}

		m.Set(3, 3, 42)
		if got := v.At(2, 2); got != 42 {
			t.Errorf("write to parent not visible in view: got %v, want 42", got)
		}
	})

	t.Run("append to view does not modify parent", func(t *testing.T) {
		cases := []struct {
			name                               string
			rowStart, rowEnd, colStart, colEnd int
		}{
			{"inner block", 1, 2, 2, 3},
			{"single element", 2, 2, 2, 2},
			{"full rows", 1, 2, 1, 4},
			{"ends at last element", 2, 3, 3, 4},
		}

		for _, tc := range cases {
			m := newParent(t)
			want := rowsOf(m)
			v := m.Slice(tc.rowStart, tc.rowEnd, tc.colStart, tc.colEnd)

			if cap(v.Data) != len(v.Data) {
				t.Errorf("%s: view has spare capacity into parent: len=%d cap=%d",
					tc.name, len(v.Data), cap(v.Data))
			}

			_ = append(v.Data, -1, -2, -3)

			assertMat(t, m, want)
		}
	})

	t.Run("append to view of a view does not modify parents", func(t *testing.T) {
		m := newParent(t)
		want := rowsOf(m)
		outer := m.Slice(1, 3, 1, 3)
		wantOuter := rowsOf(outer)
		inner := outer.Slice(1, 2, 1, 2)

		_ = append(inner.Data, -1, -2, -3)

		assertMat(t, outer, wantOuter)
		assertMat(t, m, want)
	})

	t.Run("view bounds are enforced", func(t *testing.T) {
		m := newParent(t)
		v := m.Slice(1, 2, 1, 2)

		expectPanic(t, "At outside view columns", func() { v.At(1, 3) })
		expectPanic(t, "At outside view rows", func() { v.At(3, 1) })
	})

	t.Run("slice of a view", func(t *testing.T) {
		m := newParent(t)
		v := m.Slice(2, 3, 2, 4) // {{6, 7, 8}, {10, 11, 12}}

		assertMat(t, v.Slice(1, 2, 2, 3), [][]int{{7, 8}, {11, 12}})
	})

	t.Run("invalid bounds", func(t *testing.T) {
		cases := []struct {
			name                               string
			rowStart, rowEnd, colStart, colEnd int
		}{
			{"column end past N", 1, 2, 3, 5},
			{"row end past M", 2, 4, 1, 1},
			{"row start zero", 0, 1, 1, 1},
			{"column start zero", 1, 1, 0, 1},
			{"row start negative", -1, 1, 1, 1},
			{"column start negative", 2, 2, -1, 1},
			{"column start negative, full rows", 2, 3, -2, 4},
			{"rows inverted", 2, 1, 1, 1},
			{"columns inverted", 1, 1, 3, 2},
		}

		for _, tc := range cases {
			m := newParent(t)
			expectPanic(t, "Slice "+tc.name, func() {
				m.Slice(tc.rowStart, tc.rowEnd, tc.colStart, tc.colEnd)
			})
		}
	})
}

func TestMatrixString(t *testing.T) {
	cases := []struct {
		name string
		m    interface{ String() string }
		want string
	}{
		{
			name: "small float",
			m: mustNew(t, [][]float64{
				{1.1, 2.2, 3.3},
				{4.4, 5.5, 6.6},
				{7.7, 8.8, 9.9},
			}),
			want: "3 x 3\n1.10 2.20 3.30\n4.40 5.50 6.60\n7.70 8.80 9.90\n",
		},
		{
			name: "large float",
			m: mustNew(t, [][]float64{
				{1, 2, 3, 4, 5, 6, 7},
				{2, 2, 3, 4, 5, 6, 7},
				{3, 2, 3, 4, 5, 6, 7},
				{4, 2, 3, 4, 5, 6, 7},
			}),
			want: "4 x 7\n1.00 2.00 ... 7.00\n2.00 2.00 ... 7.00\n...\n4.00 2.00 ... 7.00\n",
		},
		{
			name: "few rows, many columns",
			m: mustNew(t, [][]int{
				{1, 2, 3, 4, 5},
				{6, 7, 8, 9, 10},
			}),
			want: "2 x 5\n1 2 ... 5\n6 7 ... 10\n",
		},
		{
			name: "many rows, few columns",
			m: mustNew(t, [][]int{
				{1, 2}, {3, 4}, {5, 6}, {7, 8}, {9, 10},
			}),
			want: "5 x 2\n1 2\n3 4\n...\n9 10\n",
		},
		{
			name: "float32",
			m:    mustNew(t, [][]float32{{0.5, -1.25}}),
			want: "1 x 2\n0.50 -1.25\n",
		},
		{
			name: "view",
			m:    viewOf(t, [][]int{{2, 3}, {5, 6}}),
			want: "2 x 2\n2 3\n5 6\n",
		},
		{
			name: "large view",
			m: viewOf(t, [][]int{
				{1, 2, 3, 4},
				{5, 6, 7, 8},
				{9, 10, 11, 12},
				{13, 14, 15, 16},
			}),
			want: "4 x 4\n1 2 ... 4\n5 6 ... 8\n...\n13 14 ... 16\n",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var got string
			expectNoPanic(t, "String", func() { got = tc.m.String() })

			if got != tc.want {
				t.Errorf("Expected:\n%s\nGot:\n%s", tc.want, got)
			}
		})
	}
}

func TestMatrixScale(t *testing.T) {
	data := [][]float64{
		{1.1, -2.2, 3.3},
		{4.4, 5.5, -6.6},
	}

	cases := []struct {
		name   string
		scalar float64
		want   [][]float64
	}{
		{"positive", 2, [][]float64{{2.2, -4.4, 6.6}, {8.8, 11.0, -13.2}}},
		{"zero", 0, [][]float64{{0, 0, 0}, {0, 0, 0}}},
		{"negative", -1, [][]float64{{-1.1, 2.2, -3.3}, {-4.4, -5.5, 6.6}}},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			m := mustNew(t, data)
			assertMat(t, mat.Scale(m, tc.scalar), tc.want)
			assertMat(t, m, data) // input unchanged
		})

		t.Run(tc.name+"/view", func(t *testing.T) {
			var got *mat.Mat[float64]
			expectNoPanic(t, "Scale", func() { got = mat.Scale(viewOf(t, data), tc.scalar) })
			if got != nil {
				assertMat(t, got, tc.want)
			}
		})
	}

	t.Run("int", func(t *testing.T) {
		m := mustNew(t, [][]int{{1, -2}, {3, 4}})
		assertMat(t, mat.Scale(m, -3), [][]int{{-3, 6}, {-9, -12}})
	})
}

func TestMatrixAddScalar(t *testing.T) {
	data := [][]float64{
		{1.1, 2.2, 3.3},
		{4.4, 5.5, 6.6},
	}

	cases := []struct {
		name   string
		scalar float64
		want   [][]float64
	}{
		{"positive", 1.5, [][]float64{{2.6, 3.7, 4.8}, {5.9, 7.0, 8.1}}},
		{"negative", -5, [][]float64{{-3.9, -2.8, -1.7}, {-0.6, 0.5, 1.6}}},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			m := mustNew(t, data)
			assertMat(t, mat.AddScalar(m, tc.scalar), tc.want)
			assertMat(t, m, data)
		})

		t.Run(tc.name+"/view", func(t *testing.T) {
			var got *mat.Mat[float64]
			expectNoPanic(t, "AddScalar", func() { got = mat.AddScalar(viewOf(t, data), tc.scalar) })
			if got != nil {
				assertMat(t, got, tc.want)
			}
		})
	}
}

func TestMatrixMap(t *testing.T) {
	t.Run("square float64", func(t *testing.T) {
		m := mustNew(t, [][]float64{{1, 2, 3}, {4, 5, 6}})
		got := mat.Map(m, func(v float64) float64 { return v * v })
		assertMat(t, got, [][]float64{{1, 4, 9}, {16, 25, 36}})
	})

	t.Run("negate int32", func(t *testing.T) {
		m := mustNew(t, [][]int32{{-1, 2, -3}, {4, -5, 6}})
		got := mat.Map(m, func(v int32) int32 { return -v })
		assertMat(t, got, [][]int32{{1, -2, 3}, {-4, 5, -6}})
	})

	t.Run("view", func(t *testing.T) {
		calls := 0
		v := viewOf(t, [][]int{{1, 2}, {3, 4}})

		var got *mat.Mat[int]
		expectNoPanic(t, "Map", func() {
			got = mat.Map(v, func(x int) int {
				calls++
				return x * 10
			})
		})

		if calls != 4 {
			t.Errorf("Map called fn %d times on a 2x2 view, want 4", calls)
		}
		if got != nil {
			assertMat(t, got, [][]int{{10, 20}, {30, 40}})
		}
	})
}

func TestMatrixTranspose(t *testing.T) {
	cases := []struct {
		name string
		in   [][]float64
		want [][]float64
	}{
		{
			name: "2x3",
			in:   [][]float64{{1.1, 2.2, 3.3}, {4.4, 5.5, 6.6}},
			want: [][]float64{{1.1, 4.4}, {2.2, 5.5}, {3.3, 6.6}},
		},
		{
			name: "square",
			in:   [][]float64{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}},
			want: [][]float64{{1, 4, 7}, {2, 5, 8}, {3, 6, 9}},
		},
		{
			name: "row vector",
			in:   [][]float64{{1, 2, 3}},
			want: [][]float64{{1}, {2}, {3}},
		},
		{
			name: "column vector",
			in:   [][]float64{{1}, {2}, {3}},
			want: [][]float64{{1, 2, 3}},
		},
		{
			name: "single element",
			in:   [][]float64{{7}},
			want: [][]float64{{7}},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			m := mustNew(t, tc.in)
			assertMat(t, mat.T(m), tc.want)
			assertMat(t, mat.Transpose(m), tc.want)
			assertMat(t, mat.T(mat.T(m)), tc.in)
		})

		t.Run(tc.name+"/view", func(t *testing.T) {
			var got *mat.Mat[float64]
			expectNoPanic(t, "Transpose", func() { got = mat.Transpose(viewOf(t, tc.in)) })
			if got != nil {
				assertMat(t, got, tc.want)
			}
		})
	}
}

func TestMatrixMin(t *testing.T) {
	t.Run("float64", func(t *testing.T) {
		m := mustNew(t, [][]float64{
			{5.5, 12.1, -3.4},
			{0.0, -10.2, 8.8},
		})

		if got := mat.Min(m); got != -10.2 {
			t.Errorf("got %v, want -10.2", got)
		}
	})

	t.Run("int", func(t *testing.T) {
		m := mustNew(t, [][]int{{3, 1}, {2, 4}})
		if got := mat.Min(m); got != 1 {
			t.Errorf("got %v, want 1", got)
		}
	})

	t.Run("view ignores elements outside the view", func(t *testing.T) {
		// All view values are above the sentinel, so a read outside the
		// view would return the sentinel as the minimum.
		v := viewOf(t, [][]int{{100, 101}, {102, 103}})

		var got int
		expectNoPanic(t, "Min", func() { got = mat.Min(v) })
		if got != 100 {
			t.Errorf("got %v, want 100", got)
		}
	})

	t.Run("empty matrix panics", func(t *testing.T) {
		empty := &mat.Mat[float64]{Data: []float64{}}
		expectPanic(t, "Min on empty matrix", func() { mat.Min(empty) })
	})
}

func TestMatrixMax(t *testing.T) {
	t.Run("float64", func(t *testing.T) {
		m := mustNew(t, [][]float64{
			{-5.5, 12.1, -3.4},
			{0.0, 102.4, 8.8},
		})

		if got := mat.Max(m); got != 102.4 {
			t.Errorf("got %v, want 102.4", got)
		}
	})

	t.Run("all negative", func(t *testing.T) {
		m := mustNew(t, [][]int{{-3, -1}, {-2, -4}})
		if got := mat.Max(m); got != -1 {
			t.Errorf("got %v, want -1", got)
		}
	})

	t.Run("view ignores elements outside the view", func(t *testing.T) {
		v := viewOf(t, [][]int{{1, 2}, {3, 4}})

		var got int
		expectNoPanic(t, "Max", func() { got = mat.Max(v) })
		if got != 4 {
			t.Errorf("got %v, want 4", got)
		}
	})

	t.Run("empty matrix panics", func(t *testing.T) {
		empty := &mat.Mat[float64]{Data: []float64{}}
		expectPanic(t, "Max on empty matrix", func() { mat.Max(empty) })
	})
}

// Min and Max propagate NaN: if any element is NaN, the result is NaN,
// wherever the NaN is.
func TestMatrixMinMaxNaN(t *testing.T) {
	nan := math.NaN()

	cases := []struct {
		name string
		data [][]float64
	}{
		{"first", [][]float64{{nan, 1, 2}, {3, 4, 5}}},
		{"middle", [][]float64{{1, 2, 3}, {4, nan, 5}}},
		{"last", [][]float64{{1, 2, 3}, {4, 5, nan}}},
		{"all", [][]float64{{nan, nan}, {nan, nan}}},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			m := mustNew(t, tc.data)
			if got := mat.Min(m); !math.IsNaN(got) {
				t.Errorf("Min: got %v, want NaN", got)
			}
			if got := mat.Max(m); !math.IsNaN(got) {
				t.Errorf("Max: got %v, want NaN", got)
			}
		})

		t.Run(tc.name+"/view", func(t *testing.T) {
			var gotMin, gotMax float64
			expectNoPanic(t, "Min", func() { gotMin = mat.Min(viewOf(t, tc.data)) })
			expectNoPanic(t, "Max", func() { gotMax = mat.Max(viewOf(t, tc.data)) })
			if !math.IsNaN(gotMin) {
				t.Errorf("Min: got %v, want NaN", gotMin)
			}
			if !math.IsNaN(gotMax) {
				t.Errorf("Max: got %v, want NaN", gotMax)
			}
		})
	}

	t.Run("float32", func(t *testing.T) {
		m := mustNew(t, [][]float32{{1, float32(nan), 2}})
		if got := mat.Min(m); !math.IsNaN(float64(got)) {
			t.Errorf("Min: got %v, want NaN", got)
		}
		if got := mat.Max(m); !math.IsNaN(float64(got)) {
			t.Errorf("Max: got %v, want NaN", got)
		}
	})
}

// SliceRows uses 1-based, inclusive row indices.
func TestSliceRows(t *testing.T) {
	data := [][]float64{
		{1, 2, 3}, // row 1
		{4, 5, 6}, // row 2
		{7, 8, 9}, // row 3
	}

	cases := []struct {
		name       string
		start, end int
		want       [][]float64
	}{
		{"last two rows", 2, 3, [][]float64{{4, 5, 6}, {7, 8, 9}}},
		{"first two rows", 1, 2, [][]float64{{1, 2, 3}, {4, 5, 6}}},
		{"all rows", 1, 3, data},
		{"single first row", 1, 1, [][]float64{{1, 2, 3}}},
		{"single middle row", 2, 2, [][]float64{{4, 5, 6}}},
		{"single last row", 3, 3, [][]float64{{7, 8, 9}}},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var got *mat.Mat[float64]
			expectNoPanic(t, "SliceRows", func() { got = mat.SliceRows(mustNew(t, data), tc.start, tc.end) })
			if got != nil {
				assertMat(t, got, tc.want)
			}
		})

		t.Run(tc.name+"/view", func(t *testing.T) {
			var got *mat.Mat[float64]
			expectNoPanic(t, "SliceRows", func() { got = mat.SliceRows(viewOf(t, data), tc.start, tc.end) })
			if got != nil {
				assertMat(t, got, tc.want)
			}
		})
	}

	// SliceRows returns a view that shares data with the source matrix.
	t.Run("shares data with source", func(t *testing.T) {
		m := mustNew(t, [][]int32{{10, 20}, {30, 40}, {50, 60}})

		var got *mat.Mat[int32]
		expectNoPanic(t, "SliceRows", func() { got = mat.SliceRows(m, 2, 3) })
		if got == nil {
			return
		}

		got.Set(1, 2, 999)
		if v := m.At(2, 2); v != 999 {
			t.Errorf("write through SliceRows result not visible in source: m.At(2, 2) = %v, want 999", v)
		}

		m.Set(3, 1, 555)
		if v := got.At(2, 1); v != 555 {
			t.Errorf("write to source not visible in SliceRows result: got.At(2, 1) = %v, want 555", v)
		}

		// Rows outside the slice must be untouched.
		assertMat(t, mat.SliceRows(m, 1, 1), [][]int32{{10, 20}})
	})

	t.Run("shares data with source view", func(t *testing.T) {
		v := viewOf(t, [][]int{{1, 2}, {3, 4}, {5, 6}})

		var got *mat.Mat[int]
		expectNoPanic(t, "SliceRows", func() { got = mat.SliceRows(v, 2, 3) })
		if got == nil {
			return
		}

		got.Set(2, 2, 999)
		if x := v.At(3, 2); x != 999 {
			t.Errorf("write through SliceRows result not visible in source view: v.At(3, 2) = %v, want 999", x)
		}

		// Only the targeted element of the source view changed.
		assertMat(t, v, [][]int{{1, 2}, {3, 4}, {5, 999}})
	})

	t.Run("invalid ranges panic", func(t *testing.T) {
		m := mustNew(t, data)

		cases := []struct {
			name       string
			start, end int
		}{
			{"start greater than end", 3, 2},
			{"start zero", 0, 2},
			{"start negative", -1, 2},
			{"end past last row", 1, 4},
			{"start past last row", 4, 4},
		}

		for _, tc := range cases {
			expectPanic(t, "SliceRows "+tc.name, func() { mat.SliceRows(m, tc.start, tc.end) })
		}
	})
}

// GetRows uses 1-based row indices.
func TestGetRows(t *testing.T) {
	data := [][]int{
		{1, 2, 3}, // row 1
		{4, 5, 6}, // row 2
		{7, 8, 9}, // row 3
	}

	cases := []struct {
		name    string
		indices []int
		want    [][]int
	}{
		{"single row", []int{2}, [][]int{{4, 5, 6}}},
		{"in order", []int{1, 2, 3}, data},
		{"reordered", []int{3, 1}, [][]int{{7, 8, 9}, {1, 2, 3}}},
		{"duplicates", []int{2, 2, 1}, [][]int{{4, 5, 6}, {4, 5, 6}, {1, 2, 3}}},
		{"last row", []int{3}, [][]int{{7, 8, 9}}},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var got *mat.Mat[int]
			expectNoPanic(t, "GetRows", func() { got = mat.GetRows(mustNew(t, data), tc.indices) })
			if got != nil {
				assertMat(t, got, tc.want)
			}
		})

		t.Run(tc.name+"/view", func(t *testing.T) {
			var got *mat.Mat[int]
			expectNoPanic(t, "GetRows", func() { got = mat.GetRows(viewOf(t, data), tc.indices) })
			if got != nil {
				assertMat(t, got, tc.want)
			}
		})
	}

	t.Run("deep copy", func(t *testing.T) {
		m := mustNew(t, data)

		var got *mat.Mat[int]
		expectNoPanic(t, "GetRows", func() { got = mat.GetRows(m, []int{1}) })
		if got == nil {
			return
		}

		got.Set(1, 1, 999)
		if m.At(1, 1) != 1 {
			t.Error("GetRows did not copy; modifying the result changed the source")
		}
	})

	t.Run("invalid indices panic", func(t *testing.T) {
		m := mustNew(t, data)

		expectPanic(t, "GetRows empty indices", func() { mat.GetRows(m, []int{}) })
		expectPanic(t, "GetRows nil indices", func() { mat.GetRows(m, nil) })
		expectPanic(t, "GetRows index zero", func() { mat.GetRows(m, []int{0}) })
		expectPanic(t, "GetRows negative index", func() { mat.GetRows(m, []int{-1}) })
		expectPanic(t, "GetRows index past last row", func() { mat.GetRows(m, []int{4}) })
	})
}
