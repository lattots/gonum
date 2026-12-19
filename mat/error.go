package mat

import (
	"errors"
)

var (
	ErrShape           = errors.New("mat: dimension mismatch")
	ErrIndexOutOfRange = errors.New("mat: index out of range")
	ErrZeroLength      = errors.New("mat: zero length in matrix dimension")

	ErrNotVector     = errors.New("mat: input matrix is not vector")
	ErrVecZeroLength = errors.New("mat: vector length is zero")
)
