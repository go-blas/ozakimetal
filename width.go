package ozakimetal

import (
	"encoding/binary"
	"fmt"

	"github.com/go-blas/blas/ozaki"
	"github.com/go-macos/metal"
)

// The kernel is written for a SIMD-group of 32 lanes (tid / 32, blockDim = 32)
// and keeps one 32 x 64 scratch row per SIMD-group of the threadgroup, indexed
// by simdgroup_index_in_threadgroup, so a threadgroup holds at most 32
// SIMD-groups, i.e. 1024 threads, and whole SIMD-groups only.
//
// go-macos/metal (v0.8.0, the latest release) keeps the pipeline's
// threadExecutionWidth and maxTotalThreadsPerThreadgroup unexported, so both
// are measured on the pipeline that runs the kernel: its own code writes the
// MSL builtins threads_per_simdgroup and threads_per_threadgroup into a small
// buffer (buffer 4) when thread 0 runs it. Dispatch gives a 1-D grid of n
// threads a threadgroup of min(maxTotalThreadsPerThreadgroup, n) threads
// (go-macos/metal grid.go), so a probe of probeThreads > 1024 threads reports
// the pipeline's maximum group (or probeThreads if the maximum is larger).
// Apple's MTLComputePipelineState reference defines the two properties:
// threadExecutionWidth is the number of threads the GPU executes together,
// maxTotalThreadsPerThreadgroup the most threads one group may hold, and it
// depends on the pipeline's resource use, so it can differ between the half
// and the float kernel.

const (
	// simdWidth is the SIMD-group width the kernel is written for.
	simdWidth = 32
	// maxGroup is the largest threadgroup the kernel's scratch allows.
	maxGroup = 32 * simdWidth
	// probeThreads is the grid of the probe: above maxGroup, so that a group
	// larger than the kernel allows shows as such.
	probeThreads = 2 * maxGroup
)

// geometry is what one pipeline reports about itself.
type geometry struct {
	simd  int // threads_per_simdgroup
	group int // threads_per_threadgroup of the probe dispatch
}

// GeometryError reports a pipeline whose threadgroup geometry the kernel
// cannot run on. It wraps ozaki.ErrBackend; use errors.As to read the numbers.
type GeometryError struct {
	SIMDWidth int // measured threads per SIMD-group
	GroupSize int // measured threads per threadgroup (the pipeline's maximum, capped at the probe size)
}

func (e *GeometryError) Error() string {
	return fmt.Sprintf("%v: the pipeline's SIMD-group width is %d and its threadgroup %d threads, the kernel needs width %d and a group that is a multiple of %d, at most %d",
		ozaki.ErrBackend, e.SIMDWidth, e.GroupSize, simdWidth, simdWidth, maxGroup)
}

// Unwrap makes errors.Is(err, ozaki.ErrBackend) hold.
func (e *GeometryError) Unwrap() error { return ozaki.ErrBackend }

// geometryOf measures a pipeline built on dev. A seam: the tests replace it to
// present a pipeline of another geometry.
var geometryOf = measureGeometry

// geometrySteps are the device calls measureGeometry makes, one seam each, that
// the tests replace to fail a step a healthy GPU never fails.
var geometrySteps = struct {
	newBuffer func(*metal.Device, int) (*metal.Buffer, error)
	run       func(*metal.Device, func(*metal.Encoder)) error
}{
	newBuffer: (*metal.Device).NewBuffer,
	run:       (*metal.Device).Run,
}

// newGeoBuffer makes the 8-byte buffer the kernel's thread 0 writes the
// geometry to (buffer 4).
func newGeoBuffer(dev *metal.Device) (*metal.Buffer, error) {
	buf, err := geometrySteps.newBuffer(dev, 8)
	if err != nil {
		return nil, fmt.Errorf("%w: allocating the geometry buffer: %w", ozaki.ErrBackend, err)
	}
	return buf, nil
}

// measureGeometry runs the kernel's own pipeline on an empty problem (no
// block: every thread returns after its first lines) over probeThreads threads
// and reads what thread 0 wrote to geo.
func measureGeometry(dev *metal.Device, pipe *metal.Pipeline, geo *metal.Buffer) (geometry, error) {
	clear(geo.Bytes())
	p := params{BlocksN: 1} // Kp = 0 and no block: no operand is read
	if err := geometrySteps.run(dev, func(e *metal.Encoder) {
		e.Use(pipe)
		e.Buffer(0, geo)
		e.Buffer(1, geo)
		e.Buffer(2, geo)
		metal.Constant(e, 3, &p)
		e.Buffer(4, geo)
		e.Dispatch(probeThreads)
	}); err != nil {
		return geometry{}, fmt.Errorf("running the geometry probe: %w", err)
	}
	b := geo.Bytes()
	return geometry{
		simd:  int(binary.LittleEndian.Uint32(b[0:])),
		group: int(binary.LittleEndian.Uint32(b[4:])),
	}, nil
}

// requireGeometry measures the pipeline and refuses it unless the kernel can
// run on it. A pipeline whose geometry cannot be measured is refused too. Both
// errors wrap ozaki.ErrBackend; a measurement failure also wraps its cause.
func requireGeometry(dev *metal.Device, pipe *metal.Pipeline, geo *metal.Buffer) error {
	g, err := geometryOf(dev, pipe, geo)
	if err != nil {
		return fmt.Errorf("%w: measuring the pipeline's geometry: %w", ozaki.ErrBackend, err)
	}
	return checkGeometry(g)
}

// checkGeometry refuses a SIMD-group width other than simdWidth and a
// threadgroup that is not a positive multiple of simdWidth of at most maxGroup
// threads. It checks the numbers it is given, nothing else.
func checkGeometry(g geometry) error {
	if g.simd != simdWidth || g.group <= 0 || g.group%simdWidth != 0 || g.group > maxGroup {
		return &GeometryError{SIMDWidth: g.simd, GroupSize: g.group}
	}
	return nil
}
