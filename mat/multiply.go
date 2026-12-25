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

func Mul[T number.Num](m1, m2 *Mat[T]) *Mat[T] {
	if m1.n != m2.m {
		panic(ErrShape)
	}

	resdata := make([]T, m1.m*m2.n)
	res := &Mat[T]{
		m:      m1.m,
		n:      m2.n,
		stride: m2.n,
		data:   resdata,
	}

	mulParallel(m1, m2, res)
	return res
}

// dotSerialAccumulate computes res += m1 * m2.
func mulSerialAccumulate[T number.Num](m1, m2, res *Mat[T]) {
	for i := 0; i < res.m; i++ {
		resRow := res.data[i*res.stride : i*res.stride+res.n]
		m1Row := m1.data[i*m1.stride : i*m1.stride+m1.n]

		for m1i, m1v := range m1Row {
			m2Row := m2.data[m1i*m2.stride : m1i*m2.stride+m2.n]

			for m2i, m2v := range m2Row {
				resRow[m2i] += m1v * m2v
			}
		}
	}
}

func mulSerial[T number.Num](m1, m2, res *Mat[T]) {
	for i := 0; i < res.m; i++ {
		clear(res.data[i*res.stride : i*res.stride+res.n])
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
	for i := 0; i < res.m; i++ {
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

func MulElem[T number.Num](m1, m2 *Mat[T]) *Mat[T] {
	if m1.m != m2.m || m1.n != m2.n {
		panic(ErrShape)
	}

	data := make([]T, m1.m*m1.n)
	for r := range m1.m {
		m1RowStart := r * m1.stride
		m2RowStart := r * m2.stride
		resRowStart := r * m1.n
		for c := range m1.n {
			v1 := m1.data[m1RowStart+c]
			v2 := m2.data[m2RowStart+c]
			data[resRowStart+c] = v1 * v2
		}
	}

	return &Mat[T]{
		m:      m1.m,
		n:      m1.n,
		stride: m1.n,
		data:   data,
	}
}

// blockCount calculates the number of blocks in each dimension with n number of elements.
func blockCount(n, blockSize int) int {
	return (n + blockSize - 1) / blockSize
}
