package ozakimetal

import (
	"fmt"
	"math"
	"math/bits"

	"github.com/go-blas/blas/ozaki"
)

// The argument checks of Residues live here, in plain Go with no GPU, so the
// tests (and the fuzz target) run them on every OS.

const (
	// maxModulus is the largest modulus: 2^InputBits, the bound of
	// ozaki.BatchBackend for an 8-bit backend.
	maxModulus = 1 << 8
	// maxModuli bounds len(ms); the scheme uses at most a few dozen. It bounds
	// the table of powers of two (len(ms) x (top+1) uint32) and the encoded
	// work of one submission.
	maxModuli = 1024
)

// maxGrid bounds the threads of one dispatch (a uint32 in the kernel
// arguments, and an int on 32-bit words). A variable so a test can lower it.
var maxGrid uint64 = math.MaxInt32

// batchDims is what the checks learned about a call: the sizes of the device
// buffers and the largest exponent of the operands.
type batchDims struct {
	mp, np, kp int // padded dimensions
	blocks     int // SIMD-groups of the GEMM dispatch
	top        int // largest e >= 0 with 2^e in a (binary64 exponent - 1075), 0 if none
	rawA, rawB int // bytes of the binary64 operands
	opA, opB   int // bytes of the residue operands
	resBytes   int // bytes of the residue planes
	tabBytes   int // bytes of the table of powers of two
}

// mulChecked multiplies non-negative numbers, reporting false when the product
// exceeds limit (so it cannot wrap an int, on any word size).
func mulChecked(limit uint64, xs ...uint64) (uint64, bool) {
	p := uint64(1)
	for _, x := range xs {
		hi, lo := bits.Mul64(p, x)
		if hi != 0 || lo > limit {
			return 0, false
		}
		p = lo
	}
	return p, true
}

// checkBatchShape validates everything about a Residues call that does not
// need the operand values: the signs, the lengths (against the dimensions
// without overflowing), the moduli, and the device buffer sizes. A wrong
// argument wraps ozaki.ErrArg, a problem too large for one GPU buffer wraps
// ozaki.ErrSize. Nothing is allocated here.
func checkBatchShape(m, n, k int, na, nbt int, ms []int64, nres int, half bool, limit int64) (batchDims, error) {
	var d batchDims
	if m < 0 || n < 0 || k < 0 {
		return d, fmt.Errorf("%w: negative dimension m=%d n=%d k=%d", ozaki.ErrArg, m, n, k)
	}
	lim := uint64(limit)
	mk, ok1 := mulChecked(math.MaxInt, uint64(m), uint64(k))
	nk, ok2 := mulChecked(math.MaxInt, uint64(n), uint64(k))
	mn, ok3 := mulChecked(math.MaxInt, uint64(m), uint64(n))
	tot, ok4 := mulChecked(math.MaxInt, mn, uint64(len(ms)))
	if !(ok1 && ok2 && ok3 && ok4) || uint64(na) != mk || uint64(nbt) != nk || uint64(nres) != tot {
		return d, fmt.Errorf("%w: lengths a=%d bt=%d res=%d do not match m=%d n=%d k=%d and %d moduli", ozaki.ErrArg, na, nbt, nres, m, n, k, len(ms))
	}
	if len(ms) < 1 {
		return d, fmt.Errorf("%w: no modulus", ozaki.ErrArg)
	}
	if len(ms) > maxModuli {
		return d, fmt.Errorf("%w: %d moduli, at most %d", ozaki.ErrArg, len(ms), maxModuli)
	}
	for _, mod := range ms {
		if mod < 2 || mod > maxModulus {
			return d, fmt.Errorf("%w: modulus %d outside 2..%d", ozaki.ErrArg, mod, maxModulus)
		}
	}
	if m == 0 || n == 0 || k == 0 {
		return d, nil // nothing to upload; the residues are all zero
	}
	// The padded dimensions and every buffer, in uint64 with a limit check at
	// each step, before anything is allocated.
	esz := uint64(4)
	if half {
		esz = 2
	}
	tooBig := func(what string) error {
		return fmt.Errorf("%w: m=%d n=%d k=%d, %d moduli: %s does not fit one GPU buffer (limit %d bytes)", ozaki.ErrSize, m, n, k, len(ms), what, limit)
	}
	if uint64(m) > lim || uint64(n) > lim || uint64(k) > lim {
		return d, tooBig("a dimension")
	}
	mp, np, kp := roundUp64(uint64(m), blockDim), roundUp64(uint64(n), blockDim), roundUp64(uint64(k), kStep)
	var ok bool
	var v uint64
	// every buffer is strictly below limit, like MatMul's
	check := func(what string, xs ...uint64) (uint64, error) {
		v, ok = mulChecked(lim-1, xs...)
		if !ok {
			return 0, tooBig(what)
		}
		return v, nil
	}
	for _, c := range []struct {
		what string
		dst  *int
		xs   []uint64
	}{
		{"the operand a", &d.rawA, []uint64{uint64(m), uint64(k), 8}},
		{"the operand bt", &d.rawB, []uint64{uint64(n), uint64(k), 8}},
		{"the residues of a", &d.opA, []uint64{mp, kp, esz}},
		{"the residues of bt", &d.opB, []uint64{np, kp, esz}},
		{"the residue planes", &d.resBytes, []uint64{uint64(len(ms)), uint64(m), uint64(n), 2}},
	} {
		u, err := check(c.what, c.xs...)
		if err != nil {
			return batchDims{}, err
		}
		*c.dst = int(u)
	}
	// The grids: the residue kernel runs one thread per padded element and the
	// GEMM 32 threads per 32 x 32 block. Both are bounded by the buffers above
	// (so they cannot be reached with the real limit), but the bound is checked
	// here against maxGrid, so that it is enforced, not only argued.
	blocks := mp / blockDim * (np / blockDim)
	for _, g := range []struct {
		what string
		xs   []uint64
	}{
		{"the residue grid of a", []uint64{mp, kp}},
		{"the residue grid of bt", []uint64{np, kp}},
		{"the GEMM grid", []uint64{blocks, 32}},
	} {
		if _, ok := mulChecked(maxGrid, g.xs...); !ok {
			return batchDims{}, tooBig(g.what)
		}
	}
	d.mp, d.np, d.kp, d.blocks = int(mp), int(np), int(kp), int(blocks)
	return d, nil
}

func roundUp64(x, to uint64) uint64 { return (x + to - 1) / to * to }

// scanOperand checks that every entry of v is a finite integer and returns the
// largest e >= 0 such that an entry has the form M * 2^e with M a 53-bit
// significand (binary exponent - 1075, 0 when every entry is below 2^53). The
// kernel's table of powers of two is sized by it.
func scanOperand(v []float64) (int, error) {
	top := 0
	for _, x := range v {
		b := math.Float64bits(x)
		ex := int(b>>52) & 0x7ff
		if ex == 0x7ff {
			return 0, fmt.Errorf("%w: non-finite operand", ozaki.ErrArg)
		}
		if x != math.Trunc(x) {
			return 0, fmt.Errorf("%w: operand %v is not an integer", ozaki.ErrArg, x)
		}
		top = max(top, ex-1075)
	}
	return top, nil
}

// tableBytes bounds the table of powers of two: top <= 971 for a finite binary64,
// so len(ms) x (top+1) uint32 is at most 4 MiB.
func tableBytes(top, nmod int, limit int64) (int, error) {
	v, ok := mulChecked(uint64(limit)-1, uint64(nmod), uint64(top)+1, 4)
	if !ok {
		return 0, fmt.Errorf("%w: the table of powers of two does not fit one GPU buffer", ozaki.ErrSize)
	}
	return int(v), nil
}
