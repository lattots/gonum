package mat_test

import (
	"fmt"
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

		_, stride := m.RawData()
		if _, n := m.Dims(); stride != n {
			t.Errorf("new matrix should be compact: stride=%d, n=%d", stride, n)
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
		name := fmt.Sprintf("(%d, %d)", d.m, d.n)
		expectPanicErr(t, "Zeros"+name, mat.ErrZeroLength, func() { mat.Zeros[int](d.m, d.n) })
		expectPanicErr(t, "Ones"+name, mat.ErrZeroLength, func() { mat.Ones[int](d.m, d.n) })
		expectPanicErr(t, "Random"+name, mat.ErrZeroLength, func() { mat.Random(d.m, d.n, -1.0, 1, nil) })
	}
}

func TestRandomInvalidRange(t *testing.T) {
	expectPanic(t, "Random lo == hi", func() { mat.Random(2, 2, 1.0, 1.0, nil) })
	expectPanic(t, "Random lo > hi", func() { mat.Random(2, 2, 5, 1, nil) })
}

func TestZeros(t *testing.T) {
	m := mat.Zeros[int](3, 5)

	assertMat(t, m, [][]int{
		{0, 0, 0, 0, 0},
		{0, 0, 0, 0, 0},
		{0, 0, 0, 0, 0},
	})
}

func TestOnes(t *testing.T) {
	m := mat.Ones[float32](2, 3)

	assertMat(t, m, [][]float32{
		{1, 1, 1},
		{1, 1, 1},
	})
}

// identityRows returns the n x n identity matrix as a 2D slice.
func identityRows[T number.Num](n int) [][]T {
	rows := make([][]T, n)
	for i := range rows {
		rows[i] = make([]T, n)
		rows[i][i] = 1
	}

	return rows
}

// identityOf calls mat.Identity and turns a panic into a test failure. It
// returns nil if Identity panicked.
func identityOf[T number.Num](t *testing.T, n int) *mat.Mat[T] {
	t.Helper()

	var id *mat.Mat[T]
	expectNoPanic(t, fmt.Sprintf("Identity(%d)", n), func() { id = mat.Identity[T](n) })

	return id
}

func TestIdentity(t *testing.T) {
	t.Run("values", func(t *testing.T) {
		assertMat(t, identityOf[int](t, 1), [][]int{{1}})
		assertMat(t, identityOf[int](t, 2), [][]int{{1, 0}, {0, 1}})
		assertMat(t, identityOf[int](t, 3), [][]int{
			{1, 0, 0},
			{0, 1, 0},
			{0, 0, 1},
		})
	})

	t.Run("sizes", func(t *testing.T) {
		for _, n := range []int{1, 2, 4, 7, 64, 65, 130} {
			if id := identityOf[float64](t, n); id != nil {
				assertMat(t, id, identityRows[float64](n))
			}
		}
	})

	t.Run("element types", func(t *testing.T) {
		assertMat(t, identityOf[int8](t, 3), identityRows[int8](3))
		assertMat(t, identityOf[int16](t, 3), identityRows[int16](3))
		assertMat(t, identityOf[int32](t, 3), identityRows[int32](3))
		assertMat(t, identityOf[int64](t, 3), identityRows[int64](3))
		assertMat(t, identityOf[float32](t, 3), identityRows[float32](3))
		assertMat(t, identityOf[float64](t, 3), identityRows[float64](3))
	})

	t.Run("compact layout", func(t *testing.T) {
		id := identityOf[float64](t, 5)
		if id == nil {
			return
		}

		data, stride := id.RawData()
		if stride != 5 {
			t.Errorf("stride = %d, want 5", stride)
		}
		if len(data) != 25 || cap(data) != 25 {
			t.Errorf("data len=%d cap=%d, want both 25", len(data), cap(data))
		}
	})

	t.Run("each call returns a new matrix", func(t *testing.T) {
		a := identityOf[int](t, 3)
		b := identityOf[int](t, 3)
		if a == nil || b == nil {
			return
		}

		a.Set(1, 1, 100)
		a.Set(2, 3, 5)

		assertMat(t, b, identityRows[int](3))
		assertMat(t, identityOf[int](t, 3), identityRows[int](3))
	})

	t.Run("is its own transpose", func(t *testing.T) {
		if id := identityOf[float64](t, 4); id != nil {
			assertMatEqual(t, mat.Transpose(id), id)
		}
	})

	// Multiplying by the identity must return the other matrix unchanged.
	// The sizes cover both the serial and the blocked parallel Mul paths.
	t.Run("multiplicative identity", func(t *testing.T) {
		shapes := []struct{ m, n int }{
			{1, 1}, {2, 3}, {3, 2}, {5, 5}, {70, 130}, {130, 70},
		}

		for _, sh := range shapes {
			a := mat.Random(sh.m, sh.n, -10.0, 10.0, rand.New(rand.NewPCG(uint64(sh.m), uint64(sh.n))))
			left := identityOf[float64](t, sh.m)
			right := identityOf[float64](t, sh.n)
			if left == nil || right == nil {
				continue
			}

			assertMatEqual(t, mat.Mul(left, a), a)
			assertMatEqual(t, mat.Mul(a, right), a)
		}
	})

	t.Run("multiplicative identity for views and ints", func(t *testing.T) {
		data := [][]int{{1, -2, 3}, {4, 5, -6}}
		v := viewOf(t, data)

		left := identityOf[int](t, 2)
		right := identityOf[int](t, 3)
		if left == nil || right == nil {
			return
		}

		assertMat(t, mat.Mul(left, v), data)
		assertMat(t, mat.Mul(v, right), data)
	})

	t.Run("invalid size panics", func(t *testing.T) {
		for _, n := range []int{0, -1, -100} {
			expectPanic(t, fmt.Sprintf("Identity(%d)", n), func() { mat.Identity[float64](n) })
		}
	})
}

func TestRandom(t *testing.T) {
	t.Run("float64 shape and range", func(t *testing.T) {
		m := mat.Random(10, 20, -3.0, 5.0, nil)

		rows, cols := m.Dims()
		data, stride := m.RawData()
		if rows != 10 || cols != 20 || stride != 20 || len(data) != 200 {
			t.Fatalf("wrong shape: m=%d n=%d stride=%d len=%d", rows, cols, stride, len(data))
		}

		assertInRange(t, m, -3, 5)
		assertSpread(t, m, -3, 5)
	})

	t.Run("float32 shape and range", func(t *testing.T) {
		m := mat.Random[float32](10, 10, -1, 1, nil)

		assertInRange(t, m, -1, 1)
		assertSpread(t, m, -1, 1)
	})

	t.Run("int covers every value in range", func(t *testing.T) {
		// 600 rolls of a six-sided die. The chance of missing a face is
		// about 6 * (5/6)^600, which is negligible.
		m := mat.Random(20, 30, 1, 7, nil)

		assertInRange(t, m, 1, 7)

		seen := map[int]bool{}
		data, _ := m.RawData()
		for _, v := range data {
			seen[v] = true
		}
		for v := 1; v < 7; v++ {
			if !seen[v] {
				t.Errorf("value %d never generated in 600 draws from [1, 7)", v)
			}
		}
	})

	t.Run("int negative range", func(t *testing.T) {
		m := mat.Random(10, 10, -50, -10, nil)

		assertInRange(t, m, -50, -10)
		assertSpread(t, m, -50, -10)
	})

	t.Run("int span of one", func(t *testing.T) {
		m := mat.Random(3, 3, 5, 6, nil)

		assertMat(t, m, [][]int{{5, 5, 5}, {5, 5, 5}, {5, 5, 5}})
	})

	t.Run("int8 full range does not overflow", func(t *testing.T) {
		// hi - lo = 255 does not fit in an int8.
		m := mat.Random[int8](20, 20, math.MinInt8, math.MaxInt8, nil)

		assertInRange(t, m, math.MinInt8, math.MaxInt8)
		assertSpread(t, m, math.MinInt8, math.MaxInt8)
	})

	t.Run("int64 full range does not overflow", func(t *testing.T) {
		m := mat.Random[int64](10, 10, math.MinInt64, math.MaxInt64, nil)

		assertInRange(t, m, math.MinInt64, math.MaxInt64)
		assertSpread(t, m, math.MinInt64, math.MaxInt64)
	})

	t.Run("same seed gives same values", func(t *testing.T) {
		a := mat.Random(4, 5, -1.0, 1.0, rand.New(rand.NewPCG(1, 2)))

		b := mat.Random(4, 5, -1.0, 1.0, rand.New(rand.NewPCG(1, 2)))

		if !mat.Equal(a, b) {
			t.Errorf("same seed produced different matrices:\n%v\n%v", rowsOf(a), rowsOf(b))
		}
	})

	t.Run("different seeds give different values", func(t *testing.T) {
		a := mat.Random(4, 5, -1.0, 1.0, rand.New(rand.NewPCG(1, 2)))

		b := mat.Random(4, 5, -1.0, 1.0, rand.New(rand.NewPCG(3, 4)))

		if mat.Equal(a, b) {
			t.Error("different seeds produced identical matrices")
		}
	})

	t.Run("nil generator is randomly seeded", func(t *testing.T) {
		a := mat.Random(4, 5, -1.0, 1.0, nil)

		b := mat.Random(4, 5, -1.0, 1.0, nil)

		if mat.Equal(a, b) {
			t.Error("two calls with a nil generator produced identical matrices")
		}
	})
}

// assertInRange checks that every element of m lies in [lo, hi).
func assertInRange[T number.Num](t *testing.T, m *mat.Mat[T], lo, hi T) {
	t.Helper()

	rows, cols := m.Dims()
	for i := 1; i <= rows; i++ {
		for j := 1; j <= cols; j++ {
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
	rows, cols := m.Dims()
	for i := 1; i <= rows; i++ {
		for j := 1; j <= cols; j++ {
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
		assertMatEqual(t, m.Slice(1, 3, 1, 4), m)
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
			want := newParent(t)
			v := m.Slice(tc.rowStart, tc.rowEnd, tc.colStart, tc.colEnd)

			data, _ := v.RawData()
			if cap(data) != len(data) {
				t.Errorf("%s: view has spare capacity into parent: len=%d cap=%d",
					tc.name, len(data), cap(data))
			}

			_ = append(data, -1, -2, -3)

			assertMatEqual(t, m, want)
		}
	})

	t.Run("append to view of a view does not modify parents", func(t *testing.T) {
		m := newParent(t)
		want := newParent(t)
		outer := m.Slice(1, 3, 1, 3)
		inner := outer.Slice(1, 2, 1, 2)

		data, _ := inner.RawData()
		_ = append(data, -1, -2, -3)

		assertMatEqual(t, outer, want.Slice(1, 3, 1, 3))
		assertMatEqual(t, m, want)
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
			assertMat(t, mat.Transpose(m), tc.want)
			assertMat(t, mat.Transpose(mat.Transpose(m)), tc.in)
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
		empty := &mat.Mat[float64]{}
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
		empty := &mat.Mat[float64]{}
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
			expectNoPanic(t, "SliceRows", func() { got = mustNew(t, data).SliceRows(tc.start, tc.end) })
			if got != nil {
				assertMat(t, got, tc.want)
			}
		})

		t.Run(tc.name+"/view", func(t *testing.T) {
			var got *mat.Mat[float64]
			expectNoPanic(t, "SliceRows", func() { got = viewOf(t, data).SliceRows(tc.start, tc.end) })
			if got != nil {
				assertMat(t, got, tc.want)
			}
		})
	}

	// SliceRows returns a view that shares data with the source matrix.
	t.Run("shares data with source", func(t *testing.T) {
		m := mustNew(t, [][]int32{{10, 20}, {30, 40}, {50, 60}})

		var got *mat.Mat[int32]
		expectNoPanic(t, "SliceRows", func() { got = m.SliceRows(2, 3) })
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
		assertMat(t, m.SliceRows(1, 1), [][]int32{{10, 20}})
	})

	t.Run("shares data with source view", func(t *testing.T) {
		v := viewOf(t, [][]int{{1, 2}, {3, 4}, {5, 6}})

		var got *mat.Mat[int]
		expectNoPanic(t, "SliceRows", func() { got = v.SliceRows(2, 3) })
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
			expectPanic(t, "SliceRows "+tc.name, func() { m.SliceRows(tc.start, tc.end) })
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

// equalCase describes a comparison of two matrices with the expected result.
type equalCase[T number.Num] struct {
	name string
	a, b [][]T
	want bool
}

func TestEqual(t *testing.T) {
	inf, nan := math.Inf(1), math.NaN()

	floatCases := []equalCase[float64]{
		{"identical", [][]float64{{1, 2, 3}, {4, 5, 6}}, [][]float64{{1, 2, 3}, {4, 5, 6}}, true},
		{"one element differs", [][]float64{{1, 2, 3}, {4, 5, 6}}, [][]float64{{1, 2, 3}, {4, 5, 7}}, false},
		{"last element differs slightly", [][]float64{{1, 2}, {3, 4}}, [][]float64{{1, 2}, {3, 4 + 1e-12}}, false},
		{"single element", [][]float64{{42}}, [][]float64{{42}}, true},
		{"positive and negative zero", [][]float64{{0}}, [][]float64{{math.Copysign(0, -1)}}, true},
		{"+Inf equals +Inf", [][]float64{{1, inf}}, [][]float64{{1, inf}}, true},
		{"-Inf equals -Inf", [][]float64{{-inf, 1}}, [][]float64{{-inf, 1}}, true},
		{"+Inf vs -Inf", [][]float64{{inf}}, [][]float64{{-inf}}, false},
		{"+Inf vs finite", [][]float64{{inf}}, [][]float64{{math.MaxFloat64}}, false},
		{"NaN never equal", [][]float64{{nan}}, [][]float64{{nan}}, false},
		{"NaN vs number", [][]float64{{1, nan}}, [][]float64{{1, 1}}, false},
	}

	for _, tc := range floatCases {
		for _, ma := range makers[float64]() {
			for _, mb := range makers[float64]() {
				t.Run(tc.name+"/"+ma.name+" vs "+mb.name, func(t *testing.T) {
					assertEqualResult(t, "Equal", tc.want, ma.make(t, tc.a), mb.make(t, tc.b), mat.Equal)
				})
			}
		}
	}

	intCases := []equalCase[int]{
		{"identical", [][]int{{1, 2}, {3, 4}}, [][]int{{1, 2}, {3, 4}}, true},
		{"one element differs", [][]int{{1, 2}, {3, 4}}, [][]int{{1, 2}, {3, 5}}, false},
		{"negative values", [][]int{{-1, -2}}, [][]int{{-1, -2}}, true},
	}

	for _, tc := range intCases {
		for _, ma := range makers[int]() {
			for _, mb := range makers[int]() {
				t.Run("int "+tc.name+"/"+ma.name+" vs "+mb.name, func(t *testing.T) {
					assertEqualResult(t, "Equal", tc.want, ma.make(t, tc.a), mb.make(t, tc.b), mat.Equal)
				})
			}
		}
	}

	t.Run("different shapes", func(t *testing.T) {
		assertShapeMismatch(t, "Equal", mat.Equal[float64])
	})

	t.Run("same matrix", func(t *testing.T) {
		m := mustNew(t, [][]float64{{1, 2}, {3, 4}})
		if !mat.Equal(m, m) {
			t.Error("Equal(m, m) = false, want true")
		}
	})
}

func TestEqualApprox(t *testing.T) {
	const tol = 1e-9
	inf, nan := math.Inf(1), math.NaN()

	cases := []equalCase[float64]{
		{"identical", [][]float64{{1, 2, 3}, {4, 5, 6}}, [][]float64{{1, 2, 3}, {4, 5, 6}}, true},
		{"within tolerance", [][]float64{{1, 2}, {3, 4}}, [][]float64{{1 + 1e-12, 2}, {3, 4 - 1e-12}}, true},
		{"outside tolerance", [][]float64{{1, 2}, {3, 4}}, [][]float64{{1, 2}, {3, 4 + 1e-6}}, false},
		{"absolute tolerance near zero", [][]float64{{1e-12}}, [][]float64{{2e-12}}, true},
		{"zero vs small value", [][]float64{{0}}, [][]float64{{1e-10}}, true},
		{"zero vs value past tolerance", [][]float64{{0}}, [][]float64{{1e-8}}, false},
		{"relative tolerance for large values", [][]float64{{1e12}}, [][]float64{{1e12 + 1}}, true},
		{"large values past relative tolerance", [][]float64{{1e12}}, [][]float64{{1e12 + 1e4}}, false},
		{"opposite signs", [][]float64{{1}}, [][]float64{{-1}}, false},

		{"+Inf equals +Inf", [][]float64{{1, inf}}, [][]float64{{1, inf}}, true},
		{"-Inf equals -Inf", [][]float64{{-inf, 1}}, [][]float64{{-inf, 1}}, true},
		{"+Inf vs -Inf", [][]float64{{inf}}, [][]float64{{-inf}}, false},
		{"+Inf vs 1", [][]float64{{inf}}, [][]float64{{1}}, false},
		{"1 vs +Inf", [][]float64{{1}}, [][]float64{{inf}}, false},
		{"-Inf vs 1", [][]float64{{-inf}}, [][]float64{{1}}, false},
		{"+Inf vs MaxFloat64", [][]float64{{inf}}, [][]float64{{math.MaxFloat64}}, false},
		{"-Inf vs -MaxFloat64", [][]float64{{-inf}}, [][]float64{{-math.MaxFloat64}}, false},
		{"Inf hidden among equal elements", [][]float64{{1, 2}, {3, inf}}, [][]float64{{1, 2}, {3, 4}}, false},

		{"NaN never equal", [][]float64{{nan}}, [][]float64{{nan}}, false},
		{"NaN vs number", [][]float64{{1, nan}}, [][]float64{{1, 1}}, false},
		{"NaN vs Inf", [][]float64{{nan}}, [][]float64{{inf}}, false},
	}

	approx := func(a, b *mat.Mat[float64]) bool { return mat.EqualApprox(a, b, tol) }

	for _, tc := range cases {
		for _, ma := range makers[float64]() {
			for _, mb := range makers[float64]() {
				t.Run(tc.name+"/"+ma.name+" vs "+mb.name, func(t *testing.T) {
					assertEqualResult(t, "EqualApprox", tc.want, ma.make(t, tc.a), mb.make(t, tc.b), approx)
				})
			}
		}
	}

	t.Run("different shapes", func(t *testing.T) {
		assertShapeMismatch(t, "EqualApprox", approx)
	})

	t.Run("zero tolerance requires exact match", func(t *testing.T) {
		a := mustNew(t, [][]float64{{1, 2}})
		b := mustNew(t, [][]float64{{1, 2 + 1e-15}})

		if !mat.EqualApprox(a, a, 0) {
			t.Error("EqualApprox(a, a, 0) = false, want true")
		}
		if mat.EqualApprox(a, b, 0) {
			t.Error("EqualApprox with zero tolerance accepted a different value")
		}
	})

	t.Run("infinite tolerance does not accept Inf", func(t *testing.T) {
		a := mustNew(t, [][]float64{{inf}})
		b := mustNew(t, [][]float64{{1}})

		if mat.EqualApprox(a, b, inf) {
			t.Error("EqualApprox(+Inf, 1, +Inf) = true, want false")
		}
	})

	t.Run("float32", func(t *testing.T) {
		inf32 := float32(math.Inf(1))
		f32 := func(a, b [][]float32) bool { return mat.EqualApprox(mustNew(t, a), mustNew(t, b), 1e-6) }

		if !f32([][]float32{{1, 2}}, [][]float32{{1, 2 + 1e-7}}) {
			t.Error("float32 values within tolerance compared unequal")
		}
		if f32([][]float32{{1, 2}}, [][]float32{{1, 2.1}}) {
			t.Error("float32 values outside tolerance compared equal")
		}
		if !f32([][]float32{{inf32}}, [][]float32{{inf32}}) {
			t.Error("float32 +Inf vs +Inf compared unequal")
		}
		if f32([][]float32{{inf32}}, [][]float32{{1}}) {
			t.Error("float32 +Inf vs 1 compared equal")
		}
		if f32([][]float32{{inf32}}, [][]float32{{-inf32}}) {
			t.Error("float32 +Inf vs -Inf compared equal")
		}
		if f32([][]float32{{inf32}}, [][]float32{{math.MaxFloat32}}) {
			t.Error("float32 +Inf vs MaxFloat32 compared equal")
		}
	})
}

// assertEqualResult checks that eq gives want for (a, b) and, since equality
// is symmetric, also for (b, a). It also checks that eq doesn't panic.
func assertEqualResult[T number.Num](t *testing.T, name string, want bool, a, b *mat.Mat[T], eq func(a, b *mat.Mat[T]) bool) {
	t.Helper()

	for _, order := range []struct {
		label string
		x, y  *mat.Mat[T]
	}{{"(a, b)", a, b}, {"(b, a)", b, a}} {
		var got bool
		expectNoPanic(t, name+order.label, func() { got = eq(order.x, order.y) })
		if got != want {
			t.Errorf("%s%s = %v, want %v\na:\n%v\nb:\n%v", name, order.label, got, want, a, b)
		}
	}
}

// assertShapeMismatch checks that eq returns false, without panicking, for
// matrices whose dimensions differ, including shapes with the same number of
// elements.
func assertShapeMismatch(t *testing.T, name string, eq func(a, b *mat.Mat[float64]) bool) {
	t.Helper()

	base := mustNew(t, [][]float64{{1, 2, 3}, {4, 5, 6}})
	others := map[string]*mat.Mat[float64]{
		"transposed shape": mustNew(t, [][]float64{{1, 2}, {3, 4}, {5, 6}}),
		"same data as row": mustNew(t, [][]float64{{1, 2, 3, 4, 5, 6}}),
		"fewer rows":       mustNew(t, [][]float64{{1, 2, 3}}),
		"fewer columns":    mustNew(t, [][]float64{{1, 2}, {4, 5}}),
		"view of base":     base.Slice(1, 2, 1, 2),
	}

	for label, other := range others {
		assertEqualResult(t, name+" "+label, false, base, other, eq)
	}
}

func TestRow(t *testing.T) {
	data := [][]int{
		{1, 2, 3},
		{4, 5, 6},
		{7, 8, 9},
	}

	for _, mk := range makers[int]() {
		t.Run("values/"+mk.name, func(t *testing.T) {
			m := mk.make(t, data)

			for i, want := range data {
				var got []int
				expectNoPanic(t, fmt.Sprintf("Row(%d)", i+1), func() { got = m.Row(i + 1) })
				if !slices.Equal(got, want) {
					t.Errorf("Row(%d) = %v, want %v", i+1, got, want)
				}
			}
		})

		t.Run("length and capacity equal column count/"+mk.name, func(t *testing.T) {
			m := mk.make(t, data)
			_, cols := m.Dims()

			for i := range data {
				row := m.Row(i + 1)
				if len(row) != cols || cap(row) != cols {
					t.Errorf("Row(%d): len=%d cap=%d, want both %d", i+1, len(row), cap(row), cols)
				}
			}
		})

		t.Run("writes through row are visible in matrix/"+mk.name, func(t *testing.T) {
			m := mk.make(t, data)

			m.Row(2)[1] = 50
			if got := m.At(2, 2); got != 50 {
				t.Errorf("At(2, 2) after write through Row = %v, want 50", got)
			}
		})

		t.Run("writes to matrix are visible in row/"+mk.name, func(t *testing.T) {
			m := mk.make(t, data)
			row := m.Row(3)

			m.Set(3, 3, 90)
			if row[2] != 90 {
				t.Errorf("row[2] after Set(3, 3) = %v, want 90", row[2])
			}
		})

		t.Run("append does not modify matrix/"+mk.name, func(t *testing.T) {
			for i := range data {
				m := mk.make(t, data)

				_ = append(m.Row(i+1), -1, -2, -3)

				assertMat(t, m, data)
			}
		})

		t.Run("out of bounds panics/"+mk.name, func(t *testing.T) {
			m := mk.make(t, data)

			expectPanic(t, "Row(0)", func() { m.Row(0) })
			expectPanic(t, "Row(-1)", func() { m.Row(-1) })
			expectPanic(t, "Row(4)", func() { m.Row(4) })
		})
	}

	t.Run("view row excludes parent elements", func(t *testing.T) {
		parent := mustNew(t, [][]int{
			{1, 2, 3, 4},
			{5, 6, 7, 8},
			{9, 10, 11, 12},
		})
		v := parent.Slice(2, 3, 2, 3)

		if got := v.Row(1); !slices.Equal(got, []int{6, 7}) {
			t.Errorf("view Row(1) = %v, want [6 7]", got)
		}
		if got := v.Row(2); !slices.Equal(got, []int{10, 11}) {
			t.Errorf("view Row(2) = %v, want [10 11]", got)
		}

		// Reslicing to full capacity must not reach the parent's elements.
		row := v.Row(1)
		if full := row[:cap(row)]; !slices.Equal(full, []int{6, 7}) {
			t.Errorf("view Row(1)[:cap] = %v, want [6 7]", full)
		}

		v.Row(2)[0] = 100
		if got := parent.At(3, 2); got != 100 {
			t.Errorf("parent At(3, 2) after write through view Row = %v, want 100", got)
		}

		_ = append(v.Row(1), -1)
		if got := parent.At(2, 4); got != 8 {
			t.Errorf("append to view Row overwrote parent At(2, 4): got %v, want 8", got)
		}
	})

	t.Run("single row matrix", func(t *testing.T) {
		m := mustNew(t, [][]float64{{1.5, 2.5, 3.5}})

		if got := m.Row(1); !slices.Equal(got, []float64{1.5, 2.5, 3.5}) {
			t.Errorf("Row(1) = %v, want [1.5 2.5 3.5]", got)
		}
		expectPanic(t, "Row(2) on 1-row matrix", func() { m.Row(2) })
	})

	t.Run("single column matrix", func(t *testing.T) {
		m := mustNew(t, [][]float64{{1}, {2}, {3}})

		for i := 1; i <= 3; i++ {
			if got := m.Row(i); !slices.Equal(got, []float64{float64(i)}) {
				t.Errorf("Row(%d) = %v, want [%d]", i, got, i)
			}
		}
	})

	t.Run("single column view", func(t *testing.T) {
		v := viewOf(t, [][]float64{{1}, {2}, {3}})

		for i := 1; i <= 3; i++ {
			row := v.Row(i)
			if !slices.Equal(row, []float64{float64(i)}) || cap(row) != 1 {
				t.Errorf("Row(%d) = %v (cap %d), want [%d] (cap 1)", i, row, cap(row), i)
			}
		}
	})

	t.Run("zero value matrix panics", func(t *testing.T) {
		var m mat.Mat[float64]
		expectPanic(t, "Row(1) on zero value", func() { m.Row(1) })
	})
}

// cloneOf calls m.Clone and turns a panic into a test failure. It returns nil
// if Clone panicked.
func cloneOf[T number.Num](t *testing.T, m *mat.Mat[T]) *mat.Mat[T] {
	t.Helper()

	var c *mat.Mat[T]
	expectNoPanic(t, "Clone", func() { c = mat.Clone(m) })

	return c
}

func TestClone(t *testing.T) {
	shapes := []struct {
		name string
		data [][]int
	}{
		{"1x1", [][]int{{7}}},
		{"single row", [][]int{{1, 2, 3, 4}}},
		{"single column", [][]int{{1}, {2}, {3}}},
		{"2x3", [][]int{{1, 2, 3}, {4, 5, 6}}},
		{"3x3", [][]int{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}},
		{"negative values", [][]int{{-1, -2}, {-3, -4}}},
	}

	for _, sh := range shapes {
		for _, mk := range makers[int]() {
			t.Run("values/"+sh.name+"/"+mk.name, func(t *testing.T) {
				src := mk.make(t, sh.data)

				c := cloneOf(t, src)
				if c == nil {
					return
				}

				assertMat(t, c, sh.data)
			})

			t.Run("compact layout/"+sh.name+"/"+mk.name, func(t *testing.T) {
				c := cloneOf(t, mk.make(t, sh.data))
				if c == nil {
					return
				}

				rows, cols := c.Dims()
				data, stride := c.RawData()
				if stride != cols {
					t.Errorf("clone stride = %d, want %d (column count)", stride, cols)
				}
				if len(data) != rows*cols || cap(data) != rows*cols {
					t.Errorf("clone data len=%d cap=%d, want both %d", len(data), cap(data), rows*cols)
				}
			})

			t.Run("source unchanged/"+sh.name+"/"+mk.name, func(t *testing.T) {
				src := mk.make(t, sh.data)

				cloneOf(t, src)

				assertMat(t, src, sh.data)
			})
		}
	}

	t.Run("float64", func(t *testing.T) {
		data := [][]float64{{1.5, -2.25}, {3.125, 1e-300}, {1e300, 0}}

		for _, mk := range makers[float64]() {
			if c := cloneOf(t, mk.make(t, data)); c != nil {
				assertMat(t, c, data)
			}
		}
	})

	t.Run("float32", func(t *testing.T) {
		data := [][]float32{{0.1, 0.2}, {0.3, 0.4}}

		if c := cloneOf(t, mustNew(t, data)); c != nil {
			assertMat(t, c, data)
		}
	})

	t.Run("special float values are copied", func(t *testing.T) {
		negZero := math.Copysign(0, -1)
		src := mustNew(t, [][]float64{{math.Inf(1), math.Inf(-1)}, {math.NaN(), negZero}})

		c := cloneOf(t, src)
		if c == nil {
			return
		}

		if v := c.At(1, 1); !math.IsInf(v, 1) {
			t.Errorf("At(1, 1) = %v, want +Inf", v)
		}
		if v := c.At(1, 2); !math.IsInf(v, -1) {
			t.Errorf("At(1, 2) = %v, want -Inf", v)
		}
		if v := c.At(2, 1); !math.IsNaN(v) {
			t.Errorf("At(2, 1) = %v, want NaN", v)
		}
		if v := c.At(2, 2); v != 0 || !math.Signbit(v) {
			t.Errorf("At(2, 2) = %v, want -0", v)
		}
	})

	t.Run("writes to clone do not change source", func(t *testing.T) {
		data := [][]int{{1, 2, 3}, {4, 5, 6}}

		for _, mk := range makers[int]() {
			src := mk.make(t, data)
			c := cloneOf(t, src)
			if c == nil {
				continue
			}

			c.Set(1, 1, 100)
			c.Set(2, 3, 600)
			c.Row(2)[1] = 500

			assertMat(t, src, data)
		}
	})

	t.Run("writes to source do not change clone", func(t *testing.T) {
		data := [][]int{{1, 2, 3}, {4, 5, 6}}

		for _, mk := range makers[int]() {
			src := mk.make(t, data)
			c := cloneOf(t, src)
			if c == nil {
				continue
			}

			src.Set(1, 1, 100)
			src.Set(2, 3, 600)

			assertMat(t, c, data)
		}
	})

	t.Run("clone of view excludes and detaches from parent", func(t *testing.T) {
		parentData := [][]int{
			{1, 2, 3, 4},
			{5, 6, 7, 8},
			{9, 10, 11, 12},
		}
		parent := mustNew(t, parentData)
		v := parent.Slice(2, 3, 2, 3)

		c := cloneOf(t, v)
		if c == nil {
			return
		}

		// The clone's backing data holds only the view's elements, in order.
		if data, _ := c.RawData(); !slices.Equal(data, []int{6, 7, 10, 11}) {
			t.Errorf("clone RawData = %v, want [6 7 10 11]", data)
		}

		c.Set(1, 1, 600)
		assertMat(t, parent, parentData)

		parent.Set(3, 3, 1100)
		assertMat(t, c, [][]int{{600, 7}, {10, 11}})
	})

	t.Run("append to clone row does not change clone", func(t *testing.T) {
		data := [][]int{{1, 2}, {3, 4}}

		c := cloneOf(t, mustNew(t, data))
		if c == nil {
			return
		}

		_ = append(c.Row(1), -1, -2)

		assertMat(t, c, data)
	})

	t.Run("clone of clone", func(t *testing.T) {
		data := [][]int{{1, 2}, {3, 4}, {5, 6}}

		c1 := cloneOf(t, viewOf(t, data))
		if c1 == nil {
			return
		}
		c2 := cloneOf(t, c1)
		if c2 == nil {
			return
		}

		assertMat(t, c2, data)

		c2.Set(1, 1, 100)
		assertMat(t, c1, data)
	})

	t.Run("large matrix", func(t *testing.T) {
		src := mat.Random(70, 130, -1.0, 1.0, rand.New(rand.NewPCG(1, 2)))

		if c := cloneOf(t, src); c != nil {
			assertMatEqual(t, c, src)
		}
	})

	t.Run("zero value clones to empty matrix", func(t *testing.T) {
		var m mat.Mat[float64]

		c := cloneOf(t, &m)
		if c == nil {
			return
		}

		if rows, cols := c.Dims(); rows != 0 || cols != 0 {
			t.Errorf("clone of zero value has dimensions %dx%d, want 0x0", rows, cols)
		}
	})
}
