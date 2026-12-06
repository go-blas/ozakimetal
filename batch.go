package ozakimetal

import (
	"errors"
	"fmt"
	"unsafe"

	"github.com/go-blas/blas/ozaki"
	"github.com/go-macos/metal"
)

// Batch is the Metal backend as an ozaki.BatchBackend. It embeds *Backend, so
// the plain MatMul path is unchanged and still works; Residues does, in ONE
// GPU submission and from the scaled operands uploaded once, what ozaki.Gemm
// otherwise does with one MatMul round trip per modulus and chunk: the residue
// reduction of A' and B'ᵀ modulo every modulus, the chunked exact integer GEMM
// and the final mod.
//
// An Apple GPU has no float64, so the operands go up as their binary64 bits
// (8 bytes per entry, copied, no conversion) and the reduction decodes them on
// the device. Every residue is exact integer arithmetic, so Residues equals
// ozaki.CPUBatch's output exactly (the contract of the interface).
type Batch struct {
	*Backend

	lib      *metal.Library
	red, mmb *metal.Pipeline
	xa, xb   *metal.Buffer // binary64 operands
	ra, rb   *metal.Buffer // residue operands of the modulus being computed
	rs, tb   *metal.Buffer // residue planes (uint16), table of powers of two (uint32)
}

var _ ozaki.BatchBackend = (*Batch)(nil)

// Seams the tests replace to reach the failure paths of newBatch.
var (
	batchKernelFor = batchSource
	redEntry       = "red"
	mmbEntry       = "mmb"
	geometryGate   = requireGeometry
	residueProbe   = runResidueProbe
)

// OpenBatch is Open for the batch path: it opens a Backend, builds the batch
// kernels on the same device, measures the geometry of the GEMM kernel, and
// runs a self-probe of Residues (the lying pattern, a residue plane longer
// than one int32 chunk, and operands beyond 2^53) against an independent exact
// reference; a device that gets one wrong is refused with ErrInexact (which
// wraps ozaki.ErrBackend).
func OpenBatch() (*Batch, error) {
	b, err := Open()
	if err != nil {
		return nil, err
	}
	bt, err := newBatch(b, true)
	if err != nil {
		b.Close()
		return nil, err
	}
	return bt, nil
}

// newBatch builds the batch kernels on b's device. probe=false skips the
// self-probe (the tests).
func newBatch(b *Backend, probe bool) (*Batch, error) {
	typ := "float"
	if b.half {
		typ = "half"
	}
	lib, err := b.dev.Compile(batchKernelFor(typ, b.kc))
	if err != nil {
		return nil, fmt.Errorf("%w: compiling the %s batch kernels: %v", ErrNoMatrixUnit, typ, err)
	}
	bt := &Batch{Backend: b, lib: lib}
	if bt.red, err = lib.Pipeline(redEntry); err != nil {
		bt.release()
		return nil, fmt.Errorf("%w: building the residue pipeline: %v", ErrNoMatrixUnit, err)
	}
	if bt.mmb, err = lib.Pipeline(mmbEntry); err != nil {
		bt.release()
		return nil, fmt.Errorf("%w: building the batch GEMM pipeline: %v", ErrNoMatrixUnit, err)
	}
	if err := geometryGate(b.dev, bt.mmb, b.geo); err != nil {
		bt.release()
		return nil, fmt.Errorf("batch kernel: %w", err)
	}
	if probe {
		if err := residueProbe(bt.Residues); err != nil {
			bt.release()
			return nil, err
		}
	}
	return bt, nil
}

// Name implements ozaki.Backend.
func (b *Batch) Name() string { return b.Backend.Name() + "-batch" }

// release frees the batch resources (not the embedded Backend's).
func (b *Batch) release() {
	for _, p := range []**metal.Buffer{&b.xa, &b.xb, &b.ra, &b.rb, &b.rs, &b.tb} {
		if *p != nil {
			(*p).Close()
			*p = nil
		}
	}
	if b.red != nil {
		b.red.Close()
		b.red = nil
	}
	if b.mmb != nil {
		b.mmb.Close()
		b.mmb = nil
	}
	if b.lib != nil {
		b.lib.Close()
		b.lib = nil
	}
}

// Close releases the batch resources and the embedded Backend's.
func (b *Batch) Close() {
	b.mu.Lock()
	b.release()
	b.mu.Unlock()
	b.Backend.Close()
}

type redParams struct{ Rows, K, Kp, Total, Mod, TabOff, Top uint32 }

// kcOf is the longest run of the inner dimension, a multiple of kc (the chunk
// the kernel was compiled with, b.kc: one source of truth), whose int32 sum
// cannot overflow for residues of radius mod/2 (the radius of ozaki's moduli):
// run * rho^2 <= 2^31-1.
func kcOf(kc int, mod int64) int {
	rho := mod / 2
	return max(int(lambda/(rho*rho))/kc*kc, kc)
}

// Residues implements ozaki.BatchBackend:
//
//	res[t*m*n + i*n + j] = (sum over h of a[i*k+h] * bt[j*k+h]) mod ms[t]
//
// for the integer-valued float64 operands of the scheme (any finite integer
// the format holds), with moduli in 2..256. A wrong argument wraps ozaki.ErrArg
// and a problem too large for one GPU buffer ozaki.ErrSize; nothing is
// allocated on the device before the arguments are checked.
func (b *Batch) Residues(m, n, k int, a, bt []float64, ms []int64, res []uint16) error {
	d, err := checkBatchShape(m, n, k, len(a), len(bt), ms, len(res), b.half, maxBufferBytes)
	if err != nil {
		return err
	}
	if m == 0 || n == 0 || k == 0 {
		clear(res)
		return nil
	}
	topA, err := scanOperand(a)
	if err != nil {
		return err
	}
	topB, err := scanOperand(bt)
	if err != nil {
		return err
	}
	top := max(topA, topB)
	if d.tabBytes, err = tableBytes(top, len(ms), maxBufferBytes); err != nil {
		return err
	}

	b.mu.Lock()
	defer b.mu.Unlock()
	if b.pipe == nil || b.red == nil {
		return ErrClosed
	}
	if err := errors.Join(
		b.grow(&b.xa, d.rawA), b.grow(&b.xb, d.rawB),
		b.grow(&b.ra, d.opA), b.grow(&b.rb, d.opB),
		b.grow(&b.rs, d.resBytes), b.grow(&b.tb, d.tabBytes)); err != nil {
		return err
	}
	// upload once
	copy(unsafe.Slice((*float64)(unsafe.Pointer(&b.xa.Bytes()[0])), len(a)), a)
	copy(unsafe.Slice((*float64)(unsafe.Pointer(&b.xb.Bytes()[0])), len(bt)), bt)
	tab := unsafe.Slice((*uint32)(unsafe.Pointer(&b.tb.Bytes()[0])), len(ms)*(top+1))
	for t, mod := range ms {
		p := uint32(1 % mod)
		row := tab[t*(top+1) : (t+1)*(top+1)]
		for e := range row {
			row[e] = p
			p = p * 2 % uint32(mod)
		}
	}

	mn := m * n
	blocksN := d.np / blockDim
	if err := b.run(func(e *metal.Encoder) {
		for t, mod := range ms {
			for _, o := range []struct {
				x, r *metal.Buffer
				rows int
				pad  int
			}{{b.xa, b.ra, m, d.mp}, {b.xb, b.rb, n, d.np}} {
				rp := redParams{Rows: uint32(o.rows), K: uint32(k), Kp: uint32(d.kp), Total: uint32(o.pad * d.kp),
					Mod: uint32(mod), TabOff: uint32(t * (top + 1)), Top: uint32(top)}
				e.Use(b.red)
				e.Buffer(0, o.x)
				e.Buffer(1, o.r)
				e.Buffer(2, b.tb)
				metal.Constant(e, 3, &rp)
				e.Dispatch(o.pad * d.kp)
			}
			p := params{Kp: uint32(d.kp), Np: uint32(d.np), BlocksN: uint32(blocksN), Blocks: uint32(d.blocks),
				M: uint32(m), N: uint32(n), KcO: uint32(kcOf(b.kc, mod)), Mod: uint32(mod), Plane: uint32(t * mn)}
			e.Use(b.mmb)
			e.Buffer(0, b.ra)
			e.Buffer(1, b.rb)
			e.Buffer(2, b.rs)
			metal.Constant(e, 3, &p)
			e.Buffer(4, b.geo)
			e.Dispatch(d.blocks * 32)
		}
	}); err != nil {
		return err
	}
	copy(res, unsafe.Slice((*uint16)(unsafe.Pointer(&b.rs.Bytes()[0])), len(res)))
	return nil
}
