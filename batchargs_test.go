package ozakimetal

import (
	"errors"
	"math"
	"math/bits"
	"testing"

	"github.com/go-blas/blas/ozaki"
)

// These tests need no GPU: they run on every OS.

var okMods = []int64{256, 255, 253}

// one is not a constant, so shifts of it compile where the result would not fit
// an int (32-bit platforms); the tests that use it run on 64-bit only.
var one = 1

func manyMods(n int) []int64 {
	ms := make([]int64, n)
	for i := range ms {
		ms[i] = 255
	}
	return ms
}

type shapeCase struct {
	name       string
	m, n, k    int
	na, nb, nr int
	ms         []int64
	want       error
}

func TestCheckBatchShapeRefusals(t *testing.T) {
	big := int(math.MaxInt)
	cases := []shapeCase{
		{"negative m", -1, 1, 1, 0, 1, 0, okMods, ozaki.ErrArg},
		{"negative n", 1, -1, 1, 1, 0, 0, okMods, ozaki.ErrArg},
		{"negative k", 1, 1, -1, 0, 0, 3, okMods, ozaki.ErrArg},
		{"short a", 2, 2, 2, 3, 4, 12, okMods, ozaki.ErrArg},
		{"short bt", 2, 2, 2, 4, 3, 12, okMods, ozaki.ErrArg},
		{"short res", 2, 2, 2, 4, 4, 11, okMods, ozaki.ErrArg},
		{"long res", 2, 2, 2, 4, 4, 13, okMods, ozaki.ErrArg},
		{"overflow m*k", big, 1, 2, 0, 2, 0, okMods, ozaki.ErrArg},
		{"overflow m*n", big, big, 0, 0, 0, 0, okMods, ozaki.ErrArg},
		{"overflow m*n*moduli", big / 2, 3, 0, 0, 0, 0, okMods, ozaki.ErrArg},
		{"modulus 0", 1, 1, 1, 1, 1, 1, []int64{0}, ozaki.ErrArg},
		{"modulus 1", 1, 1, 1, 1, 1, 1, []int64{1}, ozaki.ErrArg},
		{"modulus 257", 1, 1, 1, 1, 1, 1, []int64{257}, ozaki.ErrArg},
		{"modulus negative", 1, 1, 1, 1, 1, 1, []int64{-5}, ozaki.ErrArg},
		{"no modulus", 1, 1, 1, 1, 1, 0, nil, ozaki.ErrArg},
		{"no modulus huge m*n", big, big, 1, 0, 0, 0, nil, ozaki.ErrArg},
		{"negative m, lengths agree", -1, 1, 0, 0, 0, 0, okMods, ozaki.ErrArg},
		{"negative k, lengths agree", 1, 1, -1, 0, 0, 3, okMods, ozaki.ErrArg},
		{"too many moduli", 1, 1, 1, 1, 1, maxModuli + 1, manyMods(maxModuli + 1), ozaki.ErrArg},
		{"too many moduli, empty", 0, 0, 0, 0, 0, 0, manyMods(maxModuli + 1), ozaki.ErrArg},
	}
	if bits.UintSize == 64 { // these sizes do not fit an int on a 32-bit platform
		cases = append(cases,
			shapeCase{"dimension beyond a buffer", one << 40, 1, 1, one << 40, 1, one << 40 * 3, okMods, ozaki.ErrSize},
			shapeCase{"operand beyond a buffer", 1, 1, one << 33, one << 33, one << 33, 3, okMods, ozaki.ErrSize},
			shapeCase{"planes beyond a buffer", 1 << 16, 1 << 16, 1, 1 << 16, 1 << 16, 3 * one << 32, okMods, ozaki.ErrSize})
	}
	for _, c := range cases {
		_, err := checkBatchShape(c.m, c.n, c.k, c.na, c.nb, c.ms, c.nr, false, maxBufferBytes)
		if !errors.Is(err, c.want) {
			t.Errorf("%s: err = %v, want %v", c.name, err, c.want)
		}
	}
}

// The limit is strict, like MatMul's, and the same arguments pass under a
// larger one.
func TestCheckBatchShapeLimit(t *testing.T) {
	const m, n, k = 40, 40, 64
	ms := okMods
	d, err := checkBatchShape(m, n, k, m*k, n*k, ms, len(ms)*m*n, true, 1<<30)
	if err != nil {
		t.Fatal(err)
	}
	if d.mp != 64 || d.np != 64 || d.kp != 64 || d.blocks != 4 || d.rawA != m*k*8 || d.resBytes != len(ms)*m*n*2 || d.opA != 64*64*2 {
		t.Errorf("dims = %+v", d)
	}
	_, err = checkBatchShape(m, n, k, m*k, n*k, ms, len(ms)*m*n, true, int64(d.rawA))
	if !errors.Is(err, ozaki.ErrSize) {
		t.Errorf("limit == buffer size must refuse, got %v", err)
	}
}

func TestCheckBatchShapeEmpty(t *testing.T) {
	for _, c := range [][3]int{{0, 5, 3}, {5, 0, 3}, {4, 5, 0}} {
		m, n, k := c[0], c[1], c[2]
		if _, err := checkBatchShape(m, n, k, m*k, n*k, okMods, m*n*3, false, maxBufferBytes); err != nil {
			t.Errorf("%v: %v", c, err)
		}
	}
	// an empty product is accepted whatever the other dimension, which is
	// checked for its length only (no buffer is sized from it)
	if bits.UintSize == 64 {
		if _, err := checkBatchShape(one<<40, 0, 1, one<<40, 0, okMods, 0, false, maxBufferBytes); err != nil {
			t.Errorf("empty n with huge m: %v", err)
		}
	}
}

func TestScanOperand(t *testing.T) {
	top, err := scanOperand([]float64{1, -3, 1 << 52, 0})
	if err != nil || top != 0 {
		t.Errorf("small: top %d err %v", top, err)
	}
	top, err = scanOperand([]float64{math.Ldexp(1, 100)})
	if err != nil || top != 100-52 {
		t.Errorf("2^100: top %d err %v", top, err)
	}
	top, err = scanOperand([]float64{math.MaxFloat64})
	if err != nil || top != 971 {
		t.Errorf("max: top %d err %v", top, err)
	}
	for _, x := range []float64{math.NaN(), math.Inf(1), math.Inf(-1), 0.5, -2.25} {
		if _, err := scanOperand([]float64{1, x}); !errors.Is(err, ozaki.ErrArg) {
			t.Errorf("%v: err = %v", x, err)
		}
	}
}

func TestTableBytes(t *testing.T) {
	v, err := tableBytes(971, 1024, maxBufferBytes)
	if err != nil || v != 1024*972*4 {
		t.Errorf("v %d err %v", v, err)
	}
	if _, err := tableBytes(971, 1024, 1000); !errors.Is(err, ozaki.ErrSize) {
		t.Errorf("err = %v", err)
	}
}

// A refusal allocates nothing proportional to the dimensions.
func TestCheckBatchShapeAllocatesNothing(t *testing.T) {
	big := int(math.MaxInt)
	n := testing.AllocsPerRun(50, func() {
		_, _ = checkBatchShape(big, big, big, 0, 0, okMods, 0, false, maxBufferBytes)
		_, _ = checkBatchShape(one<<30, 1, 1, one<<30, 1, okMods, 3*(one<<30), false, 1<<20)
	})
	if n > 16 {
		t.Errorf("%v allocations for two refusals", n)
	}
}

func TestKcOf(t *testing.T) {
	for mod := int64(2); mod <= maxModulus; mod++ {
		kc := kcOf(mod)
		rho := mod / 2
		if kc < KC || kc%KC != 0 {
			t.Fatalf("mod %d: kc %d", mod, kc)
		}
		if kc > KC && int64(kc)*rho*rho > lambda {
			t.Fatalf("mod %d: kc %d overflows int32", mod, kc)
		}
	}
}

func FuzzCheckBatchShape(f *testing.F) {
	f.Add(2, 2, 2, 4, 4, 12, 3, int64(256), false)
	f.Add(-1, 1, 1, 0, 1, 0, 1, int64(2), true)
	f.Add(math.MaxInt, math.MaxInt, 1, 0, 0, 0, 1, int64(255), false)
	f.Add(1<<30, 1, 1, 1<<30, 1, 1<<30, 1, int64(257), true)
	f.Fuzz(func(t *testing.T, m, n, k, na, nb, nr, nmod int, mod0 int64, half bool) {
		if nmod < 0 || nmod > 2*maxModuli {
			return
		}
		ms := make([]int64, nmod)
		for i := range ms {
			ms[i] = mod0
		}
		d, err := checkBatchShape(m, n, k, na, nb, ms, nr, half, maxBufferBytes)
		if err != nil {
			if !errors.Is(err, ozaki.ErrArg) && !errors.Is(err, ozaki.ErrSize) {
				t.Fatalf("unclassified error %v", err)
			}
			return
		}
		if m < 0 || n < 0 || k < 0 || nmod < 1 || mod0 < 2 || mod0 > maxModulus {
			t.Fatalf("accepted bad arguments %d %d %d %d %d", m, n, k, nmod, mod0)
		}
		if na != m*k || nb != n*k || nr != nmod*m*n {
			t.Fatalf("accepted lengths a=%d bt=%d res=%d for m=%d n=%d k=%d moduli=%d", na, nb, nr, m, n, k, nmod)
		}
		for _, b := range []int{d.rawA, d.rawB, d.opA, d.opB, d.resBytes} {
			if b < 0 || int64(b) >= maxBufferBytes {
				t.Fatalf("buffer %d out of range", b)
			}
		}
	})
}
