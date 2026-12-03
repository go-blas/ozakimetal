// Package ozakimetal is a Metal GPU backend for the Ozaki scheme II DGEMM
// emulation of github.com/go-blas/blas/ozaki.
//
// *Backend satisfies ozaki.Backend structurally (this package does not import
// go-blas/blas outside its tests): an exact small-integer GEMM on 8-bit
// residues, run on the SIMD-group matrix unit of an Apple GPU.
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
	// ErrInexact: the self-probe found a kernel that is not exact.
	ErrInexact = errors.New("ozakimetal: the kernel is not exact")
)

// MaxK is the largest inner dimension MatMul accepts: MaxK * 2^14 <= 2^31-1,
// the largest sum an int32 holds, with every residue at full magnitude.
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
	lib     *metal.Library
	pipe    *metal.Pipeline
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
	b := &Backend{dev: dev, lib: lib, pipe: pipe, half: half, kc: kc, newBuffer: dev.NewBuffer, run: dev.Run}
	if probe {
		if err := b.selfProbe(); err != nil {
			b.releaseBuffers()
			pipe.Close()
			lib.Close()
			return nil, fmt.Errorf("%s kernel: %w", typ, err)
		}
	}
	return b, nil
}

// selfProbe is T3: the Lambda-lying pattern, on the kernel itself.
func (b *Backend) selfProbe() error {
	const m, n = blockDim + 1, blockDim + 1 // more than one block, ragged
	for _, k := range []int{KC + 1, 4 * KC} {
		a, bt := lyingPattern(m, n, k)
		c := make([]int32, m*n)
		if err := b.MatMul(m, n, k, a, k, bt, k, c, n); err != nil {
			return err
		}
		want := wantLying(k)
		for i, v := range c {
			if v != want {
				return fmt.Errorf("%w: k=%d entry %d is %d, exact value %d", ErrInexact, k, i, v, want)
			}
		}
	}
	return nil
}

// lyingPattern builds the T2 operands: the first min(k,1024) products are
// (-128)*(-128) = +2^14 and, when k > 1024, the next one is 1*1 and the rest
// (if any) are +2^14 again. So the exact sum for k = 1025 is 2^24+1, which a
// float32 accumulator that has absorbed all 1025 terms rounds to 2^24.
func lyingPattern(m, n, k int) (a, bt []int16) {
	a, bt = make([]int16, m*k), make([]int16, n*k)
	row := make([]int16, k)
	for h := range row {
		row[h] = -128
	}
	if k > KC {
		row[KC] = 1
	}
	for i := 0; i < m; i++ {
		copy(a[i*k:], row)
	}
	for j := 0; j < n; j++ {
		copy(bt[j*k:], row)
	}
	return a, bt
}

func wantLying(k int) int32 {
	if k > KC {
		return int32((k-1)*(1<<14) + 1)
	}
	return int32(k * (1 << 14))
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

// Device is the name of the GPU.
func (b *Backend) Device() string { return b.dev.Name() }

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
		b.lib.Close()
		b.dev.Close()
		b.pipe, b.lib, b.dev = nil, nil, nil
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

type params struct{ Kp, Np, BlocksN, Blocks uint32 }

// MatMul implements ozaki.Backend:
//
//	c[i*ldc+j] = sum over 0 <= h < k of a[i*lda+h] * bt[j*ldb+h]
//
// exactly, for entries of a and bt in [-128, 127] and k <= MaxK; anything else
// is an error (the scheme guarantees both).
func (b *Backend) MatMul(m, n, k int, a []int16, lda int, bt []int16, ldb int, c []int32, ldc int) error {
	if m < 0 || n < 0 || k < 0 {
		return fmt.Errorf("ozakimetal: negative dimension m=%d n=%d k=%d", m, n, k)
	}
	if k > MaxK {
		return fmt.Errorf("ozakimetal: k=%d exceeds %d, the int32 accumulator would overflow", k, MaxK)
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
	if err := errors.Join(b.pack(b.a, a, lda, m, k, mp, kp), b.pack(b.b, bt, ldb, n, k, np, kp)); err != nil {
		return err
	}
	t1 := time.Now()
	blocksN := np / blockDim
	p := params{uint32(kp), uint32(np), uint32(blocksN), uint32(mp / blockDim * blocksN)}
	if err := b.run(func(e *metal.Encoder) {
		e.Use(b.pipe)
		e.Buffer(0, b.a)
		e.Buffer(1, b.b)
		e.Buffer(2, b.c)
		metal.Constant(e, 3, &p)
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
func (b *Backend) pack(buf *metal.Buffer, src []int16, ld, rows, k, rowsPadded, kp int) error {
	raw := buf.Bytes()
	var bad uint32
	var mu sync.Mutex
	if b.half {
		dst := unsafe.Slice((*uint16)(unsafe.Pointer(&raw[0])), rowsPadded*kp)
		parallelRows(rows, rows*kp, func(lo, hi int) {
			var acc uint16
			for i := lo; i < hi; i++ {
				row, out := src[i*ld:i*ld+k], dst[i*kp:i*kp+kp]
				for h, x := range row {
					u := uint16(x + 128)
					acc |= u >> 8
					out[h] = halfTab[u&255]
				}
				clear(out[k:])
			}
			if acc != 0 {
				mu.Lock()
				bad = 1
				mu.Unlock()
			}
		})
		clear(dst[rows*kp:])
	} else {
		dst := unsafe.Slice((*uint32)(unsafe.Pointer(&raw[0])), rowsPadded*kp)
		parallelRows(rows, rows*kp, func(lo, hi int) {
			var acc uint16
			for i := lo; i < hi; i++ {
				row, out := src[i*ld:i*ld+k], dst[i*kp:i*kp+kp]
				for h, x := range row {
					u := uint16(x + 128)
					acc |= u >> 8
					out[h] = floatTab[u&255]
				}
				clear(out[k:])
			}
			if acc != 0 {
				mu.Lock()
				bad = 1
				mu.Unlock()
			}
		})
		clear(dst[rows*kp:])
	}
	if bad != 0 {
		return errors.New("ozakimetal: an operand entry is outside [-128, 127]")
	}
	return nil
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
