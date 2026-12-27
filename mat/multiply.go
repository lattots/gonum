package mat

import (
	"runtime"
	"sync"

	"github.com/lattots/gonum/number"
)

const (
	blockSize        = 64 // Number of elements in each dimension
	minParBlockCount = 4  // Minimum number of blocks for parallel multiplication
)

// Mul returns the matrix product m1·m2. It panics with ErrShape unless m1 has
// as many columns as m2 has rows. Large products are computed in parallel
// blocks, so float results can differ in the last bits from a naive loop.
func Mul[T number.Num](m1, m2 *Mat[T]) *Mat[T] {
	if m1.n != m2.m {
		panic(ErrShape)
	}

	data := make([]T, m1.m*m2.n)
	res := &Mat[T]{
		m:      m1.m,
		n:      m2.n,
		stride: m2.n,
		data:   data,
	}

	mulParallel(m1, m2, res)
	return res
}

func mulSerialAccumulate[T number.Num](m1, m2, res *Mat[T]) {
	finite := finiteRows(m2)
	K := m1.n
	for r := range m1.m {
		row1 := m1.data[r*m1.stride : r*m1.stride+K]
		dst := res.data[r*res.stride : r*res.stride+res.n]
		n := len(dst)

		k := 0
		for ; k+4 <= K; k += 4 {
			a0, a1, a2, a3 := row1[k], row1[k+1], row1[k+2], row1[k+3]
			if a0 == 0 && a1 == 0 && a2 == 0 && a3 == 0 &&
				finite[k] && finite[k+1] && finite[k+2] && finite[k+3] {
				continue
			}
			b0 := m2.data[k*m2.stride:][:n]
			b1 := m2.data[(k+1)*m2.stride:][:n]
			b2 := m2.data[(k+2)*m2.stride:][:n]
			b3 := m2.data[(k+3)*m2.stride:][:n]
			for j := range dst {
				dst[j] += a0*b0[j] + a1*b1[j] + a2*b2[j] + a3*b3[j]
			}
		}
		// Leftover when K isn't a multiple of 4.
		for ; k < K; k++ {
			a := row1[k]
			if a == 0 && finite[k] {
				continue
			}
			b := m2.data[k*m2.stride:][:n]
			for j := range dst {
				dst[j] += a * b[j]
			}
		}
	}
}

func finiteRows[T number.Num](m *Mat[T]) []bool {
	ok := make([]bool, m.m)
	for r := range m.m {
		ok[r] = true
		for _, v := range m.data[r*m.stride : r*m.stride+m.n] {
			if v-v != 0 { // NaN or ±Inf
				ok[r] = false
				break
			}
		}
	}
	return ok
}

func mulSerial[T number.Num](m1, m2, res *Mat[T]) {
	for r := range m1.m {
		clear(res.data[r*res.stride : r*res.stride+res.n])
	}

	mulSerialAccumulate(m1, m2, res)
}

func mulParallel[T number.Num](m1, m2, res *Mat[T]) {
	// Calculate the number of blocks in each output dimension.
	mBlocks := blockCount(res.m, blockSize)
	nBlocks := blockCount(res.n, blockSize)

	// Not enough output blocks to benefit from parallelization.
	if mBlocks*nBlocks < minParBlockCount {
		mulSerial(m1, m2, res)
		return
	}

	// Clear the result before accumulating partial products.
	for i := range res.m {
		clear(res.data[i*res.stride : i*res.stride+res.n])
	}

	// Calculate the number of blocks in the shared K dimension.
	kBlocks := blockCount(m1.n, blockSize)

	// Limit the number of concurrently executing goroutines.
	workers := make(chan struct{}, runtime.GOMAXPROCS(0))

	var wg sync.WaitGroup

	// Iterate over output row blocks.
	for bi := range mBlocks {
		rowStart := bi*blockSize + 1
		rowEnd := min(rowStart+blockSize-1, res.m)

		// Iterate over output column blocks.
		for bj := range nBlocks {
			colStart := bj*blockSize + 1
			colEnd := min(colStart+blockSize-1, res.n)

			// Acquire a worker slot before starting a goroutine.
			workers <- struct{}{}
			wg.Add(1)

			go func(
				rowStart, rowEnd int,
				colStart, colEnd int,
			) {
				defer wg.Done()
				defer func() {
					<-workers
				}()

				// This goroutine exclusively owns this output tile.
				resBlock := res.Slice(
					rowStart, rowEnd,
					colStart, colEnd,
				)

				// Iterate over the K dimension sequentially.
				for bk := range kBlocks {
					kStart := bk*blockSize + 1
					kEnd := min(kStart+blockSize-1, m1.n)

					// Extract the corresponding input blocks.
					m1Block := m1.Slice(
						rowStart, rowEnd,
						kStart, kEnd,
					)

					m2Block := m2.Slice(
						kStart, kEnd,
						colStart, colEnd,
					)

					// Accumulate this partial product.
					mulSerialAccumulate(m1Block, m2Block, resBlock)
				}
			}(rowStart, rowEnd, colStart, colEnd)
		}
	}

	wg.Wait()
}

// MulElem returns the element-wise (Hadamard) product of m1 and m2. It panics
// with ErrShape if their dimensions differ.
func MulElem[T number.Num](m1, m2 *Mat[T]) *Mat[T] {
	if m1.m != m2.m || m1.n != m2.n {
		panic(ErrShape)
	}
	res := newLike(m1)
	zipInto(res, m1, m2, mulRows)
	return res
}

func mulRows[T number.Num](dst, row1, row2 []T) {
	row2 = row2[:len(row1)]
	dst = dst[:len(row1)]
	for c := range row1 {
		dst[c] = row1[c] * row2[c]
	}
}

// blockCount calculates the number of blocks in each dimension with n number of elements.
func blockCount(n, blockSize int) int {
	return (n + blockSize - 1) / blockSize
}
