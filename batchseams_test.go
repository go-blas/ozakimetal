package ozakimetal

import (
	"errors"
	"strings"
	"testing"

	"github.com/go-blas/blas/ozaki"
	"github.com/go-macos/metal"
)

// The failure paths of newBatch: each stage reports its own error, wrapped as
// ErrNoMatrixUnit where the device cannot build the kernel, and leaves the
// Backend it was given usable.
func TestNewBatchReportsEachStageFailure(t *testing.T) {
	b := gpuOrSkip(t)
	real := batchKernelFor
	cases := []struct {
		name string
		set  func(t *testing.T)
		is   error
		in   string
	}{
		{"compile", func(t *testing.T) {
			swap(t, &batchKernelFor, func(string, int) string { return "this is not Metal" })
		}, ErrNoMatrixUnit, "compiling"},
		{"red pipeline", func(t *testing.T) { swap(t, &redEntry, "no_such_kernel") }, ErrNoMatrixUnit, "residue pipeline"},
		{"mmb pipeline", func(t *testing.T) { swap(t, &mmbEntry, "no_such_kernel") }, ErrNoMatrixUnit, "batch GEMM pipeline"},
		{"geometry", func(t *testing.T) {
			swap(t, &geometryGate, func(*metal.Device, *metal.Pipeline, *metal.Buffer) error { return errInjected })
		}, errInjected, "batch kernel"},
		{"probe", func(t *testing.T) {
			swap(t, &residueProbe, func(residuesFn) error { return errInjected })
		}, errInjected, ""},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			swap(t, &batchKernelFor, real)
			c.set(t)
			bt, err := newBatch(b, true)
			if bt != nil || !errors.Is(err, c.is) || !strings.Contains(err.Error(), c.in) {
				t.Fatalf("newBatch = %v, %v", bt, err)
			}
		})
	}
	// the Backend is still usable after every refusal
	x := make([]int16, 8)
	if err := b.MatMul(1, 1, 8, x, 8, x, 8, make([]int32, 1), 1); err != nil {
		t.Fatal(err)
	}
}

// OpenBatch closes the Backend it opened when the batch kernels cannot be built.
func TestOpenBatchReportsABuildFailure(t *testing.T) {
	gpuOrSkip(t).Close()
	swap(t, &mmbEntry, "no_such_kernel")
	bt, err := OpenBatch()
	if bt != nil || !errors.Is(err, ErrNoMatrixUnit) {
		t.Fatalf("OpenBatch = %v, %v", bt, err)
	}
}

func TestOpenBatchReportsTheDeviceError(t *testing.T) {
	swap(t, &openDevice, func() (*metal.Device, error) { return nil, errInjected })
	defer func() {
		if r := recover(); r != nil {
			t.Errorf("OpenBatch ignored the device error and panicked: %v", r)
		}
	}()
	bt, err := OpenBatch()
	if bt != nil || !errors.Is(err, errInjected) {
		t.Fatalf("OpenBatch = %v, %v", bt, err)
	}
}

func freshBatch(t *testing.T) *Batch {
	t.Helper()
	b := gpuOrSkip(t)
	bt, err := newBatch(b, false)
	if err != nil {
		b.Close()
		t.Fatal(err)
	}
	t.Cleanup(bt.Close)
	return bt
}

// Every device allocation Residues makes can fail, and each failure is
// reported (a dropped one would dereference a nil buffer).
func TestResiduesReportsAnAllocationFailure(t *testing.T) {
	for fail := 1; fail <= 6; fail++ {
		bt := freshBatch(t)
		var n int
		real := bt.newBuffer
		bt.newBuffer = func(size int) (*metal.Buffer, error) {
			if n++; n == fail {
				return nil, errInjected
			}
			return real(size)
		}
		func() {
			defer func() {
				if r := recover(); r != nil {
					t.Errorf("allocation %d failed: panicked: %v", fail, r)
				}
			}()
			err := bt.Residues(1, 1, 1, []float64{3}, []float64{5}, []int64{251}, make([]uint16, 1))
			if !errors.Is(err, errInjected) {
				t.Errorf("allocation %d failed: Residues = %v", fail, err)
			}
		}()
	}
}

func TestResiduesReportsAKernelFailure(t *testing.T) {
	bt := freshBatch(t)
	bt.run = func(func(*metal.Encoder)) error { return errInjected }
	err := bt.Residues(1, 1, 1, []float64{3}, []float64{5}, []int64{251}, make([]uint16, 1))
	if !errors.Is(err, errInjected) {
		t.Fatalf("Residues = %v", err)
	}
}

// A table of powers of two that does not fit a buffer is refused as ErrSize
// before anything is allocated, even though the residue planes fit.
func TestResiduesRefusesATableThatDoesNotFit(t *testing.T) {
	bt := freshBatch(t)
	a, b := []float64{1e300}, []float64{1e300}
	res := make([]uint16, 1)
	var found bool
	for limit := int64(64); limit <= 1<<16; limit *= 2 {
		swap(t, &maxBufferBytes, limit)
		err := bt.Residues(1, 1, 1, a, b, []int64{251}, res)
		if err != nil && errors.Is(err, ozaki.ErrSize) && strings.Contains(err.Error(), "table of powers") {
			found = true
			break
		}
	}
	if !found {
		t.Fatal("no buffer limit made only the table too large")
	}
}

// A negative dimension is named as such, whichever one it is.
func TestCheckBatchShapeNamesANegativeDimension(t *testing.T) {
	for _, dims := range [][3]int{{-1, 1, 1}, {1, -1, 1}, {1, 1, -1}, {-1, -1, -1}} {
		_, err := checkBatchShape(dims[0], dims[1], dims[2], 1, 1, []int64{251}, 1, true, 1<<31)
		if !errors.Is(err, ozaki.ErrArg) || !strings.Contains(err.Error(), "negative") {
			t.Errorf("dims %v: %v", dims, err)
		}
	}
}
