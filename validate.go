package ozakimetal

import (
	"errors"
	"fmt"
)

// The argument checks of MatMul live here, in plain Go with no GPU, so that
// Backend and Model share them and the tests run them on every OS.

// checkArgs validates the shape arguments of MatMul: non-negative dimensions
// and, when the product is not empty, leading dimensions and slice lengths
// that cover every element read or written (without overflowing an int).
func checkArgs(m, n, k int, a []int16, lda int, bt []int16, ldb int, c []int32, ldc int) error {
	if m < 0 || n < 0 || k < 0 {
		return fmt.Errorf("ozakimetal: negative dimension m=%d n=%d k=%d", m, n, k)
	}
	if m == 0 || n == 0 {
		return nil
	}
	if lda < k || ldb < k || ldc < n {
		return fmt.Errorf("ozakimetal: leading dimensions lda=%d ldb=%d ldc=%d for k=%d n=%d", lda, ldb, ldc, k, n)
	}
	for _, o := range []struct {
		rows, ld, have int
		name           string
	}{{m, lda, len(a), "a"}, {n, ldb, len(bt), "bt"}} {
		need, ok := span(o.rows, k, o.ld)
		if !ok || need > o.have {
			return fmt.Errorf("ozakimetal: %s has length %d, needs %d", o.name, o.have, need)
		}
	}
	if need, ok := span(m, n, ldc); !ok || need > len(c) {
		return fmt.Errorf("ozakimetal: c has length %d, needs %d", len(c), need)
	}
	return nil
}

// maxAbs is the largest magnitude among the lo..hi entries a scan saw.
func maxAbs(lo, hi int16) int32 { return max(int32(hi), -int32(lo)) }

// checkSum refuses a product whose int32 sum could overflow: every term is at
// most maxA*maxB in magnitude, so a sum of k terms is at most k*maxA*maxB.
// ozaki.Gemm sizes its K chunks by the same bound (k * rho_a * rho_b <=
// Lambda), with rho = 127 for an odd modulus, so k may exceed MaxK.
func checkSum(k int, maxA, maxB int32) error {
	p := int64(maxA) * int64(maxB)
	if p > 0 && int64(k) > lambda/p {
		return fmt.Errorf("ozakimetal: k=%d with operand magnitudes %d and %d: the int32 sum could overflow", k, maxA, maxB)
	}
	return nil
}

// scan returns the largest magnitude of the rows x k entries of src, or an
// error if one lies outside [-128, 127] (the residues the scheme produces).
func scan(src []int16, ld, rows, k int) (int32, error) {
	var lo, hi int16
	for i := 0; i < rows; i++ {
		for _, x := range src[i*ld : i*ld+k] {
			lo, hi = min(lo, x), max(hi, x)
		}
	}
	return rangeOf(lo, hi)
}

// rangeOf is the magnitude of the entries seen, or an error when they leave
// [-128, 127].
func rangeOf(lo, hi int16) (int32, error) {
	if lo < -128 || hi > 127 {
		return 0, errEntryRange
	}
	return maxAbs(lo, hi), nil
}

var errEntryRange = errors.New("ozakimetal: an operand entry is outside [-128, 127]")
