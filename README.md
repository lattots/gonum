# Gonum

A lightweight, generic linear algebra library written in Go. Gonum provides a
simple matrix type with basic matrix and vector operations.

## Installation

```sh
go get github.com/lattots/gonum
```

Import the matrix package:

```go
import "github.com/lattots/gonum/mat"
```

## Quick start

```go
package main

import (
    "fmt"
    "log"

    "github.com/lattots/gonum/mat"
)

func main() {
    a, err := mat.New([][]float64{
        {1, 2},
        {3, 4},
    })
    if err != nil {
        log.Fatal(err)
    }

    b, err := mat.New([][]float64{
        {5, 6},
        {7, 8},
    })
    if err != nil {
        log.Fatal(err)
    }

    fmt.Println(mat.Mul(a, b))
}
```

`mat.Mul` performs matrix multiplication. The example prints:

```text
2 x 2
19.00 22.00
43.00 50.00
```

## The `Mat` type

The central type is `mat.Mat[T]`, a generic matrix whose element type is one
of `int`, `int8`, `int16`, `int32`, `int64`, `float32` or `float64` (the
`number.Num` constraint). Named types such as `type Meters float64` and
unsigned integers are not supported.

Its fields are unexported. Use the methods to inspect a matrix:

```go
rows, cols := m.Dims()
v := m.At(1, 2)
m.Set(2, 1, 10)
row := m.Row(1)              // row 1 as a slice that shares m's data
data, stride := m.RawData()  // backing slice and row stride
```

`fmt.Println(m)` prints the dimensions followed by the elements. Large
matrices are abbreviated to their first two and last row and column.

### Creating matrices

```go
m, err := mat.New([][]float64{{1, 2}, {3, 4}}) // copies the data
zeros := mat.Zeros[float64](2, 3)
ones := mat.Ones[int](2, 3)
id := mat.Identity[float64](3)                 // 3 x 3 identity matrix

// Uniform values in [lo, hi). Pass a *rand.Rand (math/rand/v2) for
// reproducible values, or nil for a randomly seeded generator.
r := mat.Random[float64](2, 3, -1, 1, rand.New(rand.NewPCG(1, 2)))
```

`New` returns `mat.ErrZeroLength` for empty input and `mat.ErrShape` when the
rows have different lengths. The other constructors panic on a dimension less
than 1, and `Random` also panics unless `lo < hi` and both are finite.

### Indexing

All indices in Gonum are **1-based**, and all ranges are **inclusive** at both
ends. This applies to every function that takes an index: `At`, `Set`, `Row`,
`Slice`, `SliceRows` and `GetRows`.

```go
rows, cols := m.Dims()
m.At(1, 1)               // first element
m.At(rows, cols)         // last element
m.Slice(1, 2, 1, 2)      // rows 1-2 and columns 1-2: a 2 x 2 view
m.SliceRows(2, 2)        // row 2 only, as a view
mat.GetRows(m, []int{1}) // row 1 only, as a copy
```

An index of 0, a negative index, an index past the last row or column, or a
range whose start is after its end causes a panic.

## Operations

Unless noted otherwise, every function returns a new matrix and leaves its
inputs unchanged.

### Element-wise operations

```go
mat.Add(a, b)       // a + b
mat.Sub(a, b)       // a - b
mat.MulElem(a, b)   // element-wise (Hadamard) product
mat.Scale(a, 2)     // every element times 2
mat.AddScalar(a, 1) // every element plus 1
mat.Map(a, func(v float64) float64 { return v * v })
```

`Add`, `Sub` and `MulElem` panic with `mat.ErrShape` if the dimensions differ.

### Matrix multiplication and transpose

```go
p := mat.Mul(a, b)  // panics with mat.ErrShape unless a's columns == b's rows
t := mat.Transpose(a)
c := mat.Clone(a)   // independent copy
```

`Mul` splits large products into blocks and computes them in parallel. The
order in which floating-point products are summed differs from a naive
triple loop, so results can differ in the last bits. Compare them with
`EqualApprox` rather than `Equal`.

### Sums and broadcasting

```go
a, _ := mat.New([][]float64{{1, 2}, {3, 4}})

mat.SumRows(a)    // adds the rows together:      1 x 2 [4 6]
mat.SumColumns(a) // adds within each row:        2 x 1 [3 7]

row, _ := mat.New([][]float64{{10, 20}})
col, _ := mat.New([][]float64{{100}, {200}})

mat.AddRowVector(a, row) // adds row to every row:       [[11 22] [13 24]]
mat.AddColVector(a, col) // adds col to every column:    [[101 102] [203 204]]
```

`AddRowVector` needs a 1 x N vector and `AddColVector` an M x 1 vector
matching the matrix; otherwise they panic with `mat.ErrShape`.

### Reductions and comparison

```go
mat.Min(a) // smallest element; NaN if any element is NaN
mat.Max(a) // greatest element; NaN if any element is NaN

mat.Equal(a, b)             // same shape and exactly equal elements
mat.EqualApprox(a, b, 1e-9) // same shape and elements within tolerance
```

`EqualApprox` is available for float matrices only. The tolerance is absolute
for elements with magnitude below 1 and relative above it. Infinities are
equal only to the same infinity.

### Vectors

A vector is a `Mat` with one row or one column. Vector functions accept both,
and views of either:

```go
v1, _ := mat.New([][]float64{{1, 2, 3}})
v2, _ := mat.New([][]float64{{4, 5, 6}})

v1.IsVector()                  // true
mat.Dot(v1, v2)                // 32
mat.Norm(v1)                   // Euclidean length, 3.7416...
mat.Normalize(v1)              // unit vector in the direction of v1
mat.Cross(v1, v2)              // [-3 6 -3], 3-element vectors only
mat.CosineSimilarity(v1, v2)   // 0.9746...
```

Passing a matrix that isn't a vector panics with `mat.ErrNotVector`, and
vectors of different lengths with `mat.ErrShape`. `Normalize` and
`CosineSimilarity` panic with `mat.ErrVecZeroLength` on a zero vector.

`Normalize` is only available for `float32` and `float64` matrices, because a
unit vector generally can't be represented with integers. Passing an integer
matrix is a compile-time error.

### Selecting rows

`SliceRows` returns a **view** of a contiguous range of rows (see
[Views](#views)):

```go
x, _ := mat.New([][]float64{
    {1, 2},
    {3, 4},
    {5, 6},
})

batch := x.SliceRows(2, 3) // rows 2 and 3, shares data with x
```

`mat.GetRows` returns a **copy** of the rows at the given indices, in the given
order. Indices may repeat:

```go
picked := mat.GetRows(x, []int{3, 1, 3})
// [[5, 6],
//  [1, 2],
//  [5, 6]]
```

## Views

`Slice` and `SliceRows` create a **view** without copying the underlying data.
Changes through the view are visible in the original matrix, and changes to the
original are visible in the view:

```go
view := x.Slice(1, 3, 2, 2) // second column
view.Set(1, 1, 99)
// x.At(1, 2) is now 99
```

`Row` also shares data with its matrix: writing to the returned slice changes
the matrix. Its capacity equals its length, so `append` copies it instead of
overwriting the next row.

All operations accept views. Functions that return a new matrix always return
a contiguous one that doesn't share data with its inputs. Use `Clone` to turn
a view into an independent matrix.

### Raw data

`RawData` returns the backing slice and the row stride, for code that needs
to loop over the elements directly. Element (i, j) (1-based) is at
`data[(i-1)*stride + (j-1)]`. For a matrix from a constructor, `stride` equals
the column count. A view keeps its parent's stride, so its slice also contains
the parent's elements between the view's rows: index with the stride instead
of ranging over the whole slice.

## Errors

Invalid shapes and indices cause a panic. `New` returns its error instead.
Most panics carry one of these errors, which you can check with `errors.Is`:

| Error | Meaning |
|---|---|
| `mat.ErrShape` | Dimensions don't match the operation |
| `mat.ErrIndexOutOfRange` | An index is outside the matrix |
| `mat.ErrZeroLength` | A dimension is zero or the input is empty |
| `mat.ErrNotVector` | A vector function got a matrix with more than one row and column |
| `mat.ErrVecZeroLength` | A zero vector was passed to `Normalize` or `CosineSimilarity` |

## Development

```sh
make test   # go test -race ./...
make bench  # matrix multiplication benchmarks
```
