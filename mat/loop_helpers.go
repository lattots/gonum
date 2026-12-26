package mat

import "github.com/lattots/gonum/number"

// mapInto applies the function to all elements of src and puts the result to dst.
// src and dst must have the same shape.
func mapInto[T number.Num](dst, src *Mat[T], fn func(dst, src []T)) {
	if dst.stride == dst.n && src.stride == src.n {
		n := src.m * src.n
		fn(dst.data[:n], src.data[:n])
		return
	} else {
		for r := range src.m {
			fn(
				dst.data[r*dst.stride:r*dst.stride+dst.n],
				src.data[r*src.stride:r*src.stride+src.n],
			)
		}
	}
}

// zipInto applies the function to all elements of m1 and m2 and puts the result to dst.
// m1, m2, and dst must have the same shape.
func zipInto[T number.Num](dst, m1, m2 *Mat[T], fn func(dst, m1, m2 []T)) {
	if dst.stride == dst.n && m1.stride == m1.n && m2.stride == m2.n {
		n := m1.m * m1.n
		fn(dst.data[:n], m1.data[:n], m2.data[:n])
		return
	} else {
		for r := range m1.m {
			fn(
				dst.data[r*dst.stride:r*dst.stride+dst.n],
				m1.data[r*m1.stride:r*m1.stride+m1.n],
				m2.data[r*m2.stride:r*m2.stride+m2.n],
			)
		}
	}
}
