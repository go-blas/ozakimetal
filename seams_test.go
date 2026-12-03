package ozakimetal

import (
	"errors"
	"math"
	"runtime"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/go-macos/metal"
)

var errInjected = errors.New("injected failure")

// swap replaces a package seam for one test.
func swap[T any](t *testing.T, p *T, v T) {
	t.Helper()
	old := *p
	*p = v
	t.Cleanup(func() { *p = old })
}

func TestOpenReportsTheDeviceError(t *testing.T) {
	swap(t, &openDevice, func() (*metal.Device, error) { return nil, errInjected })
	b, err := Open()
	if b != nil || !errors.Is(err, errInjected) {
		t.Fatalf("Open = %v, %v", b, err)
	}
}

func TestOpenReportsACompileFailureAsNoMatrixUnit(t *testing.T) {
	gpuOrSkip(t)
	swap(t, &kernelFor, func(string, int) string { return "this is not Metal" })
	b, err := Open()
	if b != nil || !errors.Is(err, ErrNoMatrixUnit) || !strings.Contains(err.Error(), "compiling") {
		t.Fatalf("Open = %v, %v", b, err)
	}
}

func TestOpenReportsAMissingEntryPointAsNoMatrixUnit(t *testing.T) {
	gpuOrSkip(t)
	swap(t, &entryPoint, "no_such_kernel")
	b, err := Open()
	if b != nil || !errors.Is(err, ErrNoMatrixUnit) || !strings.Contains(err.Error(), "pipeline") {
		t.Fatalf("Open = %v, %v", b, err)
	}
}

// When the half kernel cannot be built, Open falls back to the float kernel.
func TestOpenFallsBackToTheFloatKernel(t *testing.T) {
	gpuOrSkip(t)
	real := kernelFor
	swap(t, &kernelFor, func(typ string, kc int) string {
		if typ == "half" {
			return "this is not Metal"
		}
		return real(typ, kc)
	})
	b, err := Open()
	if err != nil {
		t.Fatal(err)
	}
	defer b.Close()
	if b.Half() || b.Name() != "metal-simdgroup-float" {
		t.Fatalf("fell back to %s", b.Name())
	}
}

func TestNameFollowsTheKernel(t *testing.T) {
	gpuOrSkip(t)
	for k, want := range map[kind]string{kindHalf: "metal-simdgroup-half", kindFloat: "metal-simdgroup-float"} {
		b, err := open(KC, k, false)
		if err != nil {
			t.Fatal(err)
		}
		if b.Name() != want {
			t.Errorf("Name = %q, want %q", b.Name(), want)
		}
		b.Close()
	}
}

// A probe that cannot run the kernel is an error, not a pass.
func TestSelfProbeReportsAMatMulError(t *testing.T) {
	gpuOrSkip(t)
	b, err := open(KC, kindFloat, false)
	if err != nil {
		t.Fatal(err)
	}
	b.Close()
	if err := b.selfProbe(); !errors.Is(err, ErrClosed) {
		t.Fatalf("selfProbe on a closed backend = %v", err)
	}
}

func TestBuffersAreSizedForTheKernelAndReused(t *testing.T) {
	gpuOrSkip(t)
	for _, k := range []kind{kindHalf, kindFloat} {
		b, err := open(KC, k, false)
		if err != nil {
			t.Fatal(err)
		}
		defer b.Close()
		esz := 4
		if b.Half() {
			esz = 2
		}
		a1 := make([]int16, 33*9)
		c := make([]int32, 33*34)
		if err := b.MatMul(33, 34, 9, a1, 9, make([]int16, 34*9), 9, c, 34); err != nil {
			t.Fatal(err)
		}
		// 33 -> 64 rows, 34 -> 64 rows, 9 -> 16 along K.
		if got, want := len(b.a.Bytes()), 64*16*esz; got != want {
			t.Fatalf("half=%v: A buffer is %d bytes, want %d", b.Half(), got, want)
		}
		first := b.a
		if err := b.MatMul(2, 2, 8, a1, 9, a1, 9, c, 34); err != nil { // smaller: reuse
			t.Fatal(err)
		}
		if b.a != first {
			t.Fatal("a smaller problem reallocated the buffer")
		}
		if err := b.MatMul(33, 34, 90, make([]int16, 33*90), 90, make([]int16, 34*90), 90, c, 34); err != nil { // larger: grow
			t.Fatal(err)
		}
		if b.a == first || len(b.a.Bytes()) < 64*96*esz {
			t.Fatal("a larger problem did not grow the buffer")
		}
	}
}

func TestMatMulReportsAnAllocationFailure(t *testing.T) {
	gpuOrSkip(t)
	for fail := 1; fail <= 3; fail++ { // A, B, then C
		b, err := open(KC, kindHalf, false)
		if err != nil {
			t.Fatal(err)
		}
		var n int
		real := b.newBuffer
		b.newBuffer = func(size int) (*metal.Buffer, error) {
			if n++; n == fail {
				return nil, errInjected
			}
			return real(size)
		}
		x := make([]int16, 8)
		func() {
			defer func() {
				if r := recover(); r != nil {
					t.Errorf("allocation %d failed: panicked: %v", fail, r)
				}
			}()
			if err := b.MatMul(1, 1, 8, x, 8, x, 8, make([]int32, 1), 1); !errors.Is(err, errInjected) {
				t.Errorf("allocation %d failed: MatMul = %v", fail, err)
			}
		}()
		b.Close()
	}
}

func TestMatMulReportsAKernelFailure(t *testing.T) {
	b := gpuOrSkip(t)
	b.run = func(func(*metal.Encoder)) error { return errInjected }
	x := make([]int16, 8)
	if err := b.MatMul(1, 1, 8, x, 8, x, 8, make([]int32, 1), 1); !errors.Is(err, errInjected) {
		t.Fatalf("MatMul = %v", err)
	}
}

func TestMatMulRefusesWhatDoesNotFitABuffer(t *testing.T) {
	b := gpuOrSkip(t)
	x := make([]int16, 40*64)
	c := make([]int32, 40*40)
	swap(t, &maxBufferBytes, 4096)
	if err := b.MatMul(40, 40, 64, x, 64, x, 64, c, 40); err == nil {
		t.Fatal("a 64 x 64 x 64 padded problem fitted 4096 bytes")
	}
	swap(t, &maxBufferBytes, 1<<31)
	if err := b.MatMul(40, 40, 64, x, 64, x, 64, c, 40); err != nil {
		t.Fatal(err)
	}
}

func TestSpan(t *testing.T) {
	for _, tc := range []struct {
		rows, k, ld, want int
		ok                bool
	}{
		{0, 5, 9, 0, true},
		{1, 5, 9, 5, true},
		{3, 5, 9, 23, true},
		{math.MaxInt / 2, 4, 8, 0, false},
		{2, math.MaxInt, 1, 0, true}, // (2-1)*1 + MaxInt overflows: see below
	} {
		got, ok := span(tc.rows, tc.k, tc.ld)
		if tc.rows == 2 && tc.k == math.MaxInt {
			if ok {
				t.Errorf("span(2, MaxInt, 1) = %d, true: overflow undetected", got)
			}
			continue
		}
		if ok != tc.ok || (ok && got != tc.want) {
			t.Errorf("span(%d,%d,%d) = %d,%v, want %d,%v", tc.rows, tc.k, tc.ld, got, ok, tc.want, tc.ok)
		}
	}
}

func TestParallelRowsSmallWorkRunsOnceInline(t *testing.T) {
	old := runtime.GOMAXPROCS(4)
	defer runtime.GOMAXPROCS(old)
	for _, work := range []int{0, 1, 1 << 16} {
		var calls, lo, hi int
		func() {
			defer func() {
				if r := recover(); r != nil {
					t.Errorf("work=%d: panicked: %v", work, r)
				}
			}()
			parallelRows(9, work, func(l, h int) { calls++; lo, hi = l, h })
		}()
		if calls != 1 || lo != 0 || hi != 9 {
			t.Errorf("work=%d: %d calls, last [%d,%d), want one call over [0,9)", work, calls, lo, hi)
		}
	}
}

func TestParallelRowsCoversEveryRowOnce(t *testing.T) {
	old := runtime.GOMAXPROCS(4)
	defer runtime.GOMAXPROCS(old)
	for _, tc := range []struct{ rows, work int }{{1, 1}, {7, 10}, {7, 1 << 30}, {100, 1 << 30}, {3, 1 << 30}} {
		hits := make([]atomic.Int32, tc.rows)
		parallelRows(tc.rows, tc.work, func(lo, hi int) {
			for i := lo; i < hi; i++ {
				hits[i].Add(1)
			}
		})
		for i := range hits {
			if hits[i].Load() != 1 {
				t.Fatalf("rows=%d work=%d: row %d visited %d times", tc.rows, tc.work, i, hits[i].Load())
			}
		}
	}
}
