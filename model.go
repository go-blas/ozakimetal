package ozakimetal

import (
	"errors"
	"fmt"
)

// Model is a pure-Go model of the kernel's arithmetic, for every OS: products
// accumulate in float32, and every Kc terms the float accumulator is converted
// to int32 and added to an int32 sum. It satisfies ozaki.Backend (Lambda
// 2^31-1, 8-bit inputs).
//
// MatMul validates its arguments exactly as Backend.MatMul does (the same
// functions), so the refusals are tested on every OS.
//
// Kc = KC (1024) is exact for residues in [-128, 127]. A larger Kc is not:
// 1024 products of 2^14 followed by a product of 1 sum to 2^24+1, which
// float32 cannot hold. Model{Kc: 1032} is the model of the kernel built with a
// chunk of 1032, the broken kernel the tests must catch.
type Model struct{ Kc int }

// Name implements ozaki.Backend.
func (m Model) Name() string { return fmt.Sprintf("model-fp32acc-kc%d", m.Kc) }

// Lambda implements ozaki.Backend.
func (Model) Lambda() int64 { return lambda }

// InputBits implements ozaki.Backend.
func (Model) InputBits() int { return 8 }

// MatMul implements ozaki.Backend.
func (md Model) MatMul(m, n, k int, a []int16, lda int, bt []int16, ldb int, c []int32, ldc int) error {
	if md.Kc < 1 {
		return errors.New("ozakimetal: Model.Kc must be at least 1")
	}
	kc := max(1, md.Kc) // the guard above makes this a no-op; it keeps a mutated guard from looping forever
	if err := checkArgs(m, n, k, a, lda, bt, ldb, c, ldc); err != nil {
		return err
	}
	if m == 0 || n == 0 {
		return nil
	}
	ma, errA := scan(a, lda, m, k)
	mb, errB := scan(bt, ldb, n, k)
	if err := errors.Join(errA, errB); err != nil {
		return err
	}
	if err := checkSum(k, ma, mb); err != nil {
		return err
	}
	for i := 0; i < m; i++ {
		ar := a[i*lda : i*lda+k]
		for j := 0; j < n; j++ {
			br := bt[j*ldb : j*ldb+k]
			var sum int32
			for h0 := 0; h0 < k; h0 += kc {
				var f float32
				for h := h0; h < min(h0+kc, k); h++ {
					// The explicit conversion forbids a fused multiply-add:
					// the hardware rounds the sum, and so does the model.
					f += float32(float32(ar[h]) * float32(br[h]))
				}
				sum += int32(f)
			}
			c[i*ldc+j] = sum
		}
	}
	return nil
}
