// Package ozakimetal is a Metal GPU backend for the Ozaki scheme II DGEMM
// emulation of github.com/go-blas/blas/ozaki.
//
// *Backend satisfies ozaki.Backend structurally (the package imports
// go-blas/blas/ozaki only, in probe.go, for the ErrBackend sentinel its
// refusal of an inexact device wraps): an
// exact small-integer GEMM on 8-bit residues, run on the SIMD-group matrix
// unit of an Apple GPU.
//
// # Exactness
//
// Residues lie in [-128, 127], so a product is at most 2^14 in magnitude. The
// matrix unit accumulates in float32, which holds every integer up to 2^24, so
// the kernel converts its float accumulator to int32 and adds it to an int32
// tile every KC = 2^24/2^14 = 1024 terms; between two conversions the float
// accumulator holds a sum of at most 1024 products, an integer of magnitude at
// most 2^24, in any summation order. Hence Lambda is 2^31-1 (the int32
// accumulator, the same as ozaki.CPU): ozaki.Gemm guarantees k*rho^2 <= Lambda,
// so the int32 sum cannot overflow, and MatMul is exact. The backend adds no
// error to the scheme's bound.
//
// Exactness is measured, not assumed: Open runs the "Lambda-lying" pattern
// (1024 products of 2^14 followed by a product of 1, whose exact sum 2^24+1 a
// float32 accumulator cannot hold) on the kernel it is about to use and
// refuses to return a backend that gets it wrong.
//
// # Kernels
//
// Two kernels exist. The half kernel feeds half operands (integers up to 2048
// are exact in half) to a float accumulator; Table 6.10 of the Metal Shading
// Language Specification declares one element type for the operands and the
// accumulator, so this mixed form relies on an overload of Apple's header that
// the specification as written does not list. The float kernel is the form the
// specification does state, with float operands. Open prefers the half kernel
// and falls back to the float one if the half kernel does not compile or does
// not pass the self-probe.
package ozakimetal

import (
	"errors"
	"fmt"
	"math"
	"runtime"
	"sync"
	"time"
	"unsafe"

	"github.com/go-macos/metal"
)

// Errors. ErrUnsupported is the error of every constructor off macOS.
var (
	// ErrUnsupported: this platform has no Metal.
	ErrUnsupported = metal.ErrUnsupported
	// ErrNoMatrixUnit: the GPU does not compile a SIMD-group matrix kernel.
	ErrNoMatrixUnit = errors.New("ozakimetal: the GPU has no SIMD-group matrix support")
	// ErrInexact: the self-probe found a kernel that is not exact. The error
	// Open returns for it also wraps ozaki.ErrBackend: a device that breaks the
	// contract is refused, never used.
	ErrInexact = errors.New("ozakimetal: the kernel is not exact")
)

// MaxK is the largest inner dimension that is exact for operands of any
// magnitude: MaxK * 2^14 <= 2^31-1, the largest sum an int32 holds, with every
// residue at -128. MatMul accepts a larger k when the operands are smaller:
// it refuses only when k * max|a| * max|bt| exceeds 2^31-1 (ozaki.Gemm's K
// chunks for an odd modulus, whose residues stop at 127, are 133144 long).
const MaxK = (1<<31 - 1) >> 14 // 131071

const (
	lambda   = 1<<31 - 1
	blockDim = 32 // a SIMD-group computes a 32 x 32 block of C
	kStep    = 8  // the SIMD-group matrix step along K
)

// Stats accumulates where the time of MatMul goes.
type Stats struct {
	Calls  int
	Pack   time.Duration // CPU: int16 operands to half/float, padded, into GPU buffers
	Kernel time.Duration // GPU: encode, submit, wait
	Unpack time.Duration // CPU: int32 result out of the GPU buffer into c
}

// Backend is the Metal backend. It is safe for concurrent use (calls are
// serialised) and holds GPU buffers between calls; Close releases them.
type Backend struct {
	mu      sync.Mutex
	dev     *metal.Device
	devName string
	lib     *metal.Library
	pipe    *metal.Pipeline
	geo     *metal.Buffer // buffer 4: where the kernel's thread 0 reports the geometry
	half    bool
	kc      int
	a, b, c *metal.Buffer
	stats   Stats

	// Seams, set by build, that the tests replace to force the failures a
	// healthy GPU never shows.
	newBuffer func(int) (*metal.Buffer, error)
	run       func(func(*metal.Encoder)) error
}

// Seams of the package, replaced only by tests.
var (
	openDevice                              = metal.Default
	kernelFor      func(string, int) string = source
	entryPoint                              = "mm"
	maxBufferBytes int64                    = 1 << 31
)

// ErrClosed is returned by MatMul on a backend that was closed.
var ErrClosed = errors.New("ozakimetal: the backend is closed")

// Open returns a backend on the system's default GPU, or ErrUnsupported
// off macOS, ErrNoMatrixUnit if no SIMD-group matrix kernel compiles, or
// ErrInexact if the self-probe fails.
func Open() (*Backend, error) { return open(KC, kindAuto, true) }

type kind int

const (
	kindAuto kind = iota
	kindHalf
	kindFloat
)

// open builds a backend with chunk kc. probe=false skips the self-probe: the
// tests use it to build a deliberately broken kernel (kc = 1032).
func open(kc int, k kind, probe bool) (*Backend, error) {
	dev, err := openDevice()
	if err != nil {
		return nil, err
	}
	var errs []error
	for _, half := range []bool{true, false} {
		if (k == kindHalf && !half) || (k == kindFloat && half) {
			continue
		}
		b, err := build(dev, kc, half, probe)
		if err == nil {
			return b, nil
		}
		errs = append(errs, err)
	}
	dev.Close()
	return nil, errors.Join(errs...)
}

func build(dev *metal.Device, kc int, half, probe bool) (*Backend, error) {
	typ := "float"
	if half {
		typ = "half"
	}
	lib, err := dev.Compile(kernelFor(typ, kc))
	if err != nil {
		return nil, fmt.Errorf("%w: compiling the %s kernel: %v", ErrNoMatrixUnit, typ, err)
	}
	pipe, err := lib.Pipeline(entryPoint)
	if err != nil {
		lib.Close()
		return nil, fmt.Errorf("%w: building the %s pipeline: %v", ErrNoMatrixUnit, typ, err)
	}
	geo, err := newGeoBuffer(dev)
	if err != nil {
		pipe.Close()
		lib.Close()
		return nil, fmt.Errorf("%s kernel: %w", typ, err)
	}
	if err := requireGeometry(dev, pipe, geo); err != nil {
		geo.Close()
		pipe.Close()
		lib.Close()
		return nil, fmt.Errorf("%s kernel: %w", typ, err)
	}
	b := &Backend{dev: dev, devName: dev.Name(), lib: lib, pipe: pipe, geo: geo, half: half, kc: kc, newBuffer: dev.NewBuffer, run: dev.Run}
	if probe {
		if err := b.selfProbe(); err != nil {
			b.releaseBuffers()
			geo.Close()
			pipe.Close()
			lib.Close()
			return nil, fmt.Errorf("%s kernel: %w", typ, err)
		}
		b.stats = Stats{} // the probe's calls are not the caller's
	}
	return b, nil
}

// Name implements ozaki.Backend.
func (b *Backend) Name() string {
	if b.half {
		return "metal-simdgroup-half"
	}
	return "metal-simdgroup-float"
}

// Lambda implements ozaki.Backend: the int32 accumulator, 2^31-1.
func (*Backend) Lambda() int64 { return lambda }

// InputBits implements ozaki.Backend.
func (*Backend) InputBits() int { return 8 }

// Half reports whether the half-input kernel is in use (false: the float
// fallback kernel).
func (b *Backend) Half() bool { return b.half }

// Device is the name of the GPU; it stays available after Close.
func (b *Backend) Device() string { return b.devName }

// Stats returns the time accumulated by MatMul since Open or ResetStats.
func (b *Backend) Stats() Stats {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.stats
}

// ResetStats zeroes Stats.
func (b *Backend) ResetStats() {
	b.mu.Lock()
	b.stats = Stats{}
	b.mu.Unlock()
}

// Close releases the GPU resources. The backend must not be used afterwards.
func (b *Backend) Close() {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.releaseBuffers()
	if b.pipe != nil {
		b.pipe.Close()
		b.geo.Close()
		b.lib.Close()
		b.dev.Close()
		b.pipe, b.geo, b.lib, b.dev = nil, nil, nil, nil
	}
}

func (b *Backend) releaseBuffers() {
	for _, p := range []**metal.Buffer{&b.a, &b.b, &b.c} {
		if *p != nil {
			(*p).Close()
			*p = nil
		}
	}
}

// grow makes *p a buffer of at least n bytes.
func (b *Backend) grow(p **metal.Buffer, n int) error {
	if *p != nil && len(((*p).Bytes())) >= n {
		return nil
	}
	if *p != nil {
		(*p).Close()
		*p = nil
	}
	buf, err := b.newBuffer(n)
	if err != nil {
		return err
	}
	*p = buf
	return nil
}

func roundUp(x, to int) int { return (x + to - 1) / to * to }

// span is the length a rows x k row-major matrix with leading dimension ld
// needs, or false when it overflows an int.
func span(rows, k, ld int) (int, bool) {
	if rows == 0 {
		return 0, true
	}
	if ld != 0 && (rows-1) > (math.MaxInt-k)/ld {
		return 0, false
	}
	return (rows-1)*ld + k, true
}

// params is the constant buffer 3 of both GEMM kernels (mm and the batch
// kernel mmb): the batch kernel reads all nine fields, mm the first four.
// Both declare the same nine-field struct, so the geometry probe binds one
// size for either.
type params struct{ Kp, Np, BlocksN, Blocks, M, N, KcO, Mod, Plane uint32 }

// MatMul implements ozaki.Backend:
//
//	c[i*ldc+j] = sum over 0 <= h < k of a[i*lda+h] * bt[j*ldb+h]
//
// exactly, for entries of a and bt in [-128, 127] whose sum k * max|a| *
// max|bt| fits an int32 (always so for k <= MaxK, and for the k that
// ozaki.Gemm picks); anything else is an error.
func (b *Backend) MatMul(m, n, k int, a []int16, lda int, bt []int16, ldb int, c []int32, ldc int) error {
	if err := checkArgs(m, n, k, a, lda, bt, ldb, c, ldc); err != nil {
		return err
	}
	if m == 0 || n == 0 {
		return nil
	}
	if k == 0 {
		for i := 0; i < m; i++ {
			clear(c[i*ldc : i*ldc+n])
		}
		return nil
	}

	b.mu.Lock()
	defer b.mu.Unlock()
	if b.pipe == nil {
		return ErrClosed
	}
	mp, np, kp := roundUp(m, blockDim), roundUp(n, blockDim), roundUp(k, kStep)
	esz := 4
	if b.half {
		esz = 2
	}
	// Sizes are checked in int64 so a 32-bit build cannot wrap.
	if limit := maxBufferBytes; int64(mp)*int64(kp)*int64(esz) >= limit || int64(np)*int64(kp)*int64(esz) >= limit || int64(mp)*int64(np)*4 >= limit {
		return fmt.Errorf("ozakimetal: m=%d n=%d k=%d does not fit one GPU buffer", m, n, k)
	}
	if err := errors.Join(b.grow(&b.a, mp*kp*esz), b.grow(&b.b, np*kp*esz), b.grow(&b.c, mp*np*4)); err != nil {
		return err
	}

	t0 := time.Now()
	ma, errA := b.pack(b.a, a, lda, m, k, mp, kp)
	mb, errB := b.pack(b.b, bt, ldb, n, k, np, kp)
	if err := errors.Join(errA, errB); err != nil {
		return err
	}
	if err := checkSum(k, ma, mb); err != nil {
		return err
	}
	t1 := time.Now()
	blocksN := np / blockDim
	p := params{Kp: uint32(kp), Np: uint32(np), BlocksN: uint32(blocksN), Blocks: uint32(mp / blockDim * blocksN)}
	if err := b.run(func(e *metal.Encoder) {
		e.Use(b.pipe)
		e.Buffer(0, b.a)
		e.Buffer(1, b.b)
		e.Buffer(2, b.c)
		metal.Constant(e, 3, &p)
		e.Buffer(4, b.geo)
		e.Dispatch(int(p.Blocks) * 32)
	}); err != nil {
		return err
	}
	t2 := time.Now()
	cv := unsafe.Slice((*int32)(unsafe.Pointer(&b.c.Bytes()[0])), mp*np)
	parallelRows(m, m*n, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			copy(c[i*ldc:i*ldc+n], cv[i*np:i*np+n])
		}
	})
	t3 := time.Now()
	b.stats.Calls++
	b.stats.Pack += t1.Sub(t0)
	b.stats.Kernel += t2.Sub(t1)
	b.stats.Unpack += t3.Sub(t2)
	return nil
}

// pack converts rows x k int16 residues to half or float in buf, row length
// kp, zero-filling the k..kp tail of every row and the rows..rowsPadded rows.
// It returns the largest magnitude among the entries, or an error if one lies
// outside [-128, 127].
func (b *Backend) pack(buf *metal.Buffer, src []int16, ld, rows, k, rowsPadded, kp int) (int32, error) {
	raw := buf.Bytes()
	var mu sync.Mutex
	var lo16, hi16 int16
	merge := func(lo, hi int16) {
		mu.Lock()
		lo16, hi16 = min(lo16, lo), max(hi16, hi)
		mu.Unlock()
	}
	if b.half {
		dst := unsafe.Slice((*uint16)(unsafe.Pointer(&raw[0])), rowsPadded*kp)
		parallelRows(rows, rows*kp, func(lo, hi int) {
			var l, h16 int16
			for i := lo; i < hi; i++ {
				row, out := src[i*ld:i*ld+k], dst[i*kp:i*kp+kp]
				for h, x := range row {
					l, h16 = min(l, x), max(h16, x)
					out[h] = halfTab[uint16(x+128)&255]
				}
				clear(out[k:])
			}
			merge(l, h16)
		})
		clear(dst[rows*kp:])
	} else {
		dst := unsafe.Slice((*uint32)(unsafe.Pointer(&raw[0])), rowsPadded*kp)
		parallelRows(rows, rows*kp, func(lo, hi int) {
			var l, h16 int16
			for i := lo; i < hi; i++ {
				row, out := src[i*ld:i*ld+k], dst[i*kp:i*kp+kp]
				for h, x := range row {
					l, h16 = min(l, x), max(h16, x)
					out[h] = floatTab[uint16(x+128)&255]
				}
				clear(out[k:])
			}
			merge(l, h16)
		})
		clear(dst[rows*kp:])
	}
	return rangeOf(lo16, hi16)
}

// parallelRows runs fn over [0, rows) split across the available processors
// when the work (an element count) is large enough to pay for the goroutines.
func parallelRows(rows, work int, fn func(lo, hi int)) {
	w := min(runtime.GOMAXPROCS(0), rows, work/(1<<16))
	if w <= 1 {
		fn(0, rows)
		return
	}
	per := (rows + w - 1) / w
	var wg sync.WaitGroup
	for lo := per; lo < rows; lo += per {
		wg.Add(1)
		go func(lo, hi int) {
			defer wg.Done()
			fn(lo, hi)
		}(lo, min(lo+per, rows))
	}
	fn(0, min(per, rows)) // the caller takes the first share
	wg.Wait()
}

// halfTab and floatTab give the half and float bits of the residue x-128 at
// index x.
var (
	halfTab  [256]uint16
	floatTab [256]uint32
)

func init() {
	for i := range halfTab {
		v := i - 128
		floatTab[i] = math.Float32bits(float32(v))
		halfTab[i] = halfBits(v)
	}
}

// halfBits is the IEEE binary16 encoding of an integer with |v| <= 2048
// (exactly representable, no subnormals), built from the float32 bits.
func halfBits(v int) uint16 {
	if v == 0 {
		return 0
	}
	f := math.Float32bits(float32(v))
	sign := uint16(f>>16) & 0x8000
	exp := int((f>>23)&0xff) - 127 + 15
	man := uint16((f & 0x7fffff) >> 13)
	return sign | uint16(exp)<<10 | man
}
