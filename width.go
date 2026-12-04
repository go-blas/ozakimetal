package ozakimetal

import (
	"encoding/binary"
	"fmt"

	"github.com/go-blas/blas/ozaki"
	"github.com/go-macos/metal"
)

// The kernel hard-codes a SIMD-group of 32 lanes (tid / 32, blockDim = 32,
// scratch rows of 32): on a device whose SIMD-group has another width the
// blocks would be computed on the wrong lanes. go-macos/metal (v0.8.0, the
// latest release) keeps the pipeline's threadExecutionWidth unexported, so
// the width is measured instead, by a one-thread kernel that writes the MSL
// builtin threads_per_simdgroup into a buffer. A device whose width is not
// simdWidth is refused by Open.

// simdWidth is the SIMD-group width the kernel is written for.
const simdWidth = 32

const widthKernelSource = `
#include <metal_stdlib>
using namespace metal;
kernel void w(device uint *out [[buffer(0)]],
              uint t [[thread_position_in_grid]],
              uint w [[threads_per_simdgroup]]) {
    if (t == 0) out[0] = w;
}
`

// widthOf measures the device's SIMD-group width. A seam: the tests replace it
// to present a device of another width.
var widthOf = deviceWidth

// widthSteps are the device calls deviceWidth makes, one seam each, that the
// tests replace to fail a step a healthy GPU never fails.
var widthSteps = struct {
	compile   func(*metal.Device, string) (*metal.Library, error)
	pipeline  func(*metal.Library, string) (*metal.Pipeline, error)
	newBuffer func(*metal.Device, int) (*metal.Buffer, error)
	run       func(*metal.Device, func(*metal.Encoder)) error
}{
	compile:   (*metal.Device).Compile,
	pipeline:  (*metal.Library).Pipeline,
	newBuffer: (*metal.Device).NewBuffer,
	run:       (*metal.Device).Run,
}

func deviceWidth(dev *metal.Device) (int, error) {
	lib, err := widthSteps.compile(dev, widthKernelSource)
	if err != nil {
		return 0, fmt.Errorf("compiling the width kernel: %w", err)
	}
	defer lib.Close()
	pipe, err := widthSteps.pipeline(lib, "w")
	if err != nil {
		return 0, fmt.Errorf("building the width pipeline: %w", err)
	}
	defer pipe.Close()
	buf, err := widthSteps.newBuffer(dev, 4)
	if err != nil {
		return 0, fmt.Errorf("allocating the width buffer: %w", err)
	}
	defer buf.Close()
	clear(buf.Bytes())
	if err := widthSteps.run(dev, func(e *metal.Encoder) {
		e.Use(pipe)
		e.Buffer(0, buf)
		e.Dispatch(1)
	}); err != nil {
		return 0, fmt.Errorf("running the width kernel: %w", err)
	}
	return int(binary.LittleEndian.Uint32(buf.Bytes())), nil
}

// requireWidth measures the device's width and refuses it unless the kernel
// can run on it; a device whose width cannot be measured is refused too. Both
// errors wrap ozaki.ErrBackend.
func requireWidth(dev *metal.Device) error {
	w, err := widthOf(dev)
	if err != nil {
		return fmt.Errorf("%w: measuring the SIMD-group width: %v", ozaki.ErrBackend, err)
	}
	return checkWidth(w)
}

// checkWidth refuses a SIMD-group width other than the one the kernel is
// written for. The error wraps ozaki.ErrBackend.
func checkWidth(w int) error {
	if w != simdWidth {
		return fmt.Errorf("%w: the device's SIMD-group width is %d, the kernel needs %d", ozaki.ErrBackend, w, simdWidth)
	}
	return nil
}
