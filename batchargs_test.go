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
		kc := kcOf(KC, mod)
		rho := mod / 2
		if kc < KC || kc%KC != 0 {
			t.Fatalf("mod %d: kc %d", mod, kc)
		}
		if kc > KC && int64(kc)*rho*rho > lambda {
			t.Fatalf("mod %d: kc %d overflows int32", mod, kc)
		}
	}
	// the chunk is the argument, not the constant
	for _, chunk := range []int{8, 100, 1032} {
		for mod := int64(2); mod <= maxModulus; mod++ {
			if got := kcOf(chunk, mod); got < chunk || got%chunk != 0 {
				t.Fatalf("chunk %d mod %d: %d", chunk, mod, got)
			}
		}
	}
	// rho = 128: 2147483647/16384 = 131071 -> 131000; rho = 1: 2147483647 -> 2147483600
	if got := kcOf(100, 256); got != 131000 || kcOf(100, 2) != 2147483600 {
		t.Errorf("kcOf(100, 256) = %d, kcOf(100, 2) = %d", got, kcOf(100, 2))
	}
}

// The grid bound is enforced: with maxGrid lowered, each grid refuses with
// ErrSize, and the same call passes under the real bound.
func TestCheckBatchShapeGrids(t *testing.T) {
	const m, n, k = 64, 64, 64 // mp*kp = 4096 threads, 4 blocks = 128 threads
	ms := okMods
	call := func() error {
		_, err := checkBatchShape(m, n, k, m*k, n*k, ms, len(ms)*m*n, false, maxBufferBytes)
		return err
	}
	if err := call(); err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		name string
		grid uint64
		ok   bool
	}{{"residue grids at the limit", 4096, true}, {"residue grid one over", 4095, false}, {"every grid over", 127, false}} {
		swap(t, &maxGrid, c.grid)
		err := call()
		if c.ok && err != nil || !c.ok && !errors.Is(err, ozaki.ErrSize) {
			t.Errorf("%s: err = %v", c.name, err)
		}
	}
}

// Each residue grid on its own, by asymmetric shapes: m=32, n=1024, k=8 has
// grids a 32*8 = 256, bt 1024*8 = 8192, GEMM 32 blocks * 32 = 1024; the
// transposed shape swaps the first two.
func TestCheckBatchShapeEachResidueGrid(t *testing.T) {
	swap(t, &maxGrid, 4096)
	ms := okMods[:1]
	if _, err := checkBatchShape(32, 1024, 8, 32*8, 1024*8, ms, 32*1024, false, maxBufferBytes); !errors.Is(err, ozaki.ErrSize) {
		t.Errorf("grid of bt: err = %v", err)
	}
	if _, err := checkBatchShape(1024, 32, 8, 1024*8, 32*8, ms, 32*1024, false, maxBufferBytes); !errors.Is(err, ozaki.ErrSize) {
		t.Errorf("grid of a: err = %v", err)
	}
}

// GEMM grid alone: square shapes where the blocks*32 grid is the larger.
func TestCheckBatchShapeGEMMGridRefuses(t *testing.T) {
	// m=n=1024, k=8: residue grids 1024*8 = 8192, GEMM 1024 blocks * 32 = 32768
	swap(t, &maxGrid, 16384)
	ms := okMods[:1]
	_, err := checkBatchShape(1024, 1024, 8, 1024*8, 1024*8, ms, 1024*1024, false, maxBufferBytes)
	if !errors.Is(err, ozaki.ErrSize) {
		t.Errorf("err = %v", err)
	}
}

// Every remaining limit refuses on its own, and the value just below passes.
func TestCheckBatchShapeEachBufferLimit(t *testing.T) {
	ms := okMods
	// 40 x 40 x 64, float: rawA = rawB = 40*64*8 = 20480. The limit is strict.
	const m, n, k = 40, 40, 64
	if _, err := checkBatchShape(m, n, k, m*k, n*k, ms, len(ms)*m*n, false, 20480); !errors.Is(err, ozaki.ErrSize) {
		t.Errorf("limit == operand size: err = %v", err)
	}
	// Each padded operand and the planes alone: every other buffer is below the
	// limit. float, k=1 pads to 8: opA = mp*8*4, opB = np*8*4 (32 rows = 1024
	// bytes, 64 rows = 2048), the planes are nmod*m*n*2.
	for _, c := range []struct {
		what    string
		m, n, k int
		ms      []int64
		limit   int64
	}{
		{"the residues of a", 33, 1, 1, ms[:1], 2048},         // opA 2048; rawA 264, opB 1024
		{"the residues of bt", 1, 33, 1, ms[:1], 2048},        // opB 2048; rawB 264, opA 1024
		{"the residue planes", 1, 1, 1, manyMods(1024), 1500}, // planes 2048; opA = opB = 1024
	} {
		if _, err := checkBatchShape(c.m, c.n, c.k, c.m*c.k, c.n*c.k, c.ms, len(c.ms)*c.m*c.n, false, c.limit); !errors.Is(err, ozaki.ErrSize) {
			t.Errorf("%s: err = %v", c.what, err)
		}
		if _, err := checkBatchShape(c.m, c.n, c.k, c.m*c.k, c.n*c.k, c.ms, len(c.ms)*c.m*c.n, false, c.limit+1000); err != nil {
			t.Errorf("%s: a larger limit must pass: %v", c.what, err)
		}
	}
	if _, err := checkBatchShape(m, n, k, m*k, n*k, ms, len(ms)*m*n, false, 20481); err != nil {
		t.Errorf("limit 20481 must pass: %v", err)
	}
	// the other operand alone: a small, bt large
	if _, err := checkBatchShape(1, 40, 64, 64, 40*64, ms, 3*40, false, 20480); !errors.Is(err, ozaki.ErrSize) {
		t.Errorf("operand bt: err = %v", err)
	}
	if _, err := checkBatchShape(40, 1, 64, 40*64, 64, ms, 3*40, false, 20480); !errors.Is(err, ozaki.ErrSize) {
		t.Errorf("operand a: err = %v", err)
	}
	// 1 x 1 x 8 with a limit of 1024: the padded operands are 32*8*4 = 1024 bytes (strict)
	if _, err := checkBatchShape(1, 1, 8, 8, 8, ms, 3, false, 1024); !errors.Is(err, ozaki.ErrSize) {
		t.Errorf("padded operand: err = %v", err)
	}
	// dimensions above the limit, one at a time
	for _, d := range [][3]int{{200, 1, 1}, {1, 200, 1}, {1, 1, 200}} {
		if _, err := checkBatchShape(d[0], d[1], d[2], d[0]*d[2], d[1]*d[2], ms[:1], d[0]*d[1], false, 100); !errors.Is(err, ozaki.ErrSize) {
			t.Errorf("%v: err = %v", d, err)
		}
	}
	// the number of moduli: the most (one more is refused in TestCheckBatchShapeRefusals)
	mm := manyMods(maxModuli)
	if _, err := checkBatchShape(1, 1, 1, 1, 1, mm, maxModuli, false, maxBufferBytes); err != nil {
		t.Errorf("%d moduli: %v", maxModuli, err)
	}
	// the extreme moduli
	for _, mod := range []int64{2, maxModulus} {
		if _, err := checkBatchShape(1, 1, 1, 1, 1, []int64{mod}, 1, false, maxBufferBytes); err != nil {
			t.Errorf("modulus %d: %v", mod, err)
		}
	}
}

// The table of powers of two: the strict limit, the extreme exponent, and the
// overflow of top+1.
func TestTableBytesLimits(t *testing.T) {
	if v, err := tableBytes(971, 3, 3*972*4+1); err != nil || v != 3*972*4 {
		t.Errorf("v %d err %v", v, err)
	}
	if _, err := tableBytes(971, 3, 3*972*4); !errors.Is(err, ozaki.ErrSize) {
		t.Errorf("strict limit: %v", err)
	}
	if _, err := tableBytes(math.MaxInt, 3, maxBufferBytes); !errors.Is(err, ozaki.ErrSize) {
		t.Errorf("top = MaxInt: %v", err)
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
