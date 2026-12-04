package ozakimetal

import (
	"fmt"
	"math/rand"

	"github.com/go-blas/blas/ozaki"
)

// matMulFn is the signature of MatMul; the probe takes it as a value so that
// the tests run it on models and on deliberately broken ones, on every OS.
type matMulFn func(m, n, k int, a []int16, lda int, bt []int16, ldb int, c []int32, ldc int) error

// probeReps is how many times the probe runs every case. A device that is wrong
// only some of the time (the hosted macOS runner's "Apple Paravirtual device"
// returned a stale threadgroup-memory read in one CI run in two) must not pass
// by luck, so each repetition also draws fresh random operands.
const probeReps = 8

// selfProbe is T3: the probe below, on the kernel itself.
func (b *Backend) selfProbe() error { return runProbe(b.MatMul) }

type probeCase struct {
	name    string
	m, n, k int
	a, bt   []int16
	want    []int32
}

// runProbe returns nil when mm gives the exact result on every case, and an
// error wrapping both ErrInexact and ozaki.ErrBackend otherwise (or mm's own
// error). The cases:
//
//   - the Lambda-lying pattern (1024 products of 2^14, then 1): exact 2^24+1,
//     which a float32 sum over the whole inner dimension cannot hold;
//   - random operands, with the extreme residues -128 and 127 over-represented,
//     whose per-tile sums differ from tile to tile and whose products
//     (127*127 = 16129 needs 14 bits, a half has 11) are not exact in half
//     precision, so a kernel that rounds its products, or that reads another
//     tile's scratch, or the scratch before it was written, is caught.
//
// The shapes (33 x 33 is four blocks, ragged; 40 x 37 and k > 2048 cross chunk
// and block edges) are the ones that exercise the cross-lane exchange through
// threadgroup memory.
func runProbe(mm matMulFn) error {
	for rep := 0; rep < probeReps; rep++ {
		for _, p := range probeCases(rep) {
			c := make([]int32, p.m*p.n)
			if err := mm(p.m, p.n, p.k, p.a, p.k, p.bt, p.k, c, p.n); err != nil {
				return err
			}
			for i, v := range c {
				if v != p.want[i] {
					return fmt.Errorf("%w: %w: probe %q repetition %d, m=%d n=%d k=%d: entry (%d,%d) is %d, exact value %d",
						ErrInexact, ozaki.ErrBackend, p.name, rep, p.m, p.n, p.k, i/p.n, i%p.n, v, p.want[i])
				}
			}
		}
	}
	return nil
}

func probeCases(rep int) []probeCase {
	var out []probeCase
	for _, k := range []int{KC + 1, 4 * KC} {
		const m, n = blockDim + 1, blockDim + 1
		a, bt := lyingPattern(m, n, k)
		want := make([]int32, m*n)
		for i := range want {
			want[i] = wantLying(k)
		}
		out = append(out, probeCase{"lying", m, n, k, a, bt, want})
	}
	r := rand.New(rand.NewSource(int64(rep) + 1))
	for _, s := range [][3]int{{blockDim + 1, blockDim + 1, KC + 6}, {40, 37, 2*KC + 52}} {
		m, n, k := s[0], s[1], s[2]
		a, bt := probeOperands(r, m*k), probeOperands(r, n*k)
		out = append(out, probeCase{"random", m, n, k, a, bt, exactMatMul(m, n, k, a, bt)})
	}
	return out
}

// probeOperands draws residues, a quarter of them -128 and a quarter 127.
func probeOperands(r *rand.Rand, n int) []int16 {
	v := make([]int16, n)
	for i := range v {
		switch r.Intn(4) {
		case 0:
			v[i] = -128
		case 1:
			v[i] = 127
		default:
			v[i] = int16(r.Intn(256) - 128)
		}
	}
	return v
}

// exactMatMul is the reference of the probe: plain integer arithmetic, with
// leading dimension k on both operands.
func exactMatMul(m, n, k int, a, bt []int16) []int32 {
	c := make([]int32, m*n)
	for i := 0; i < m; i++ {
		for j := 0; j < n; j++ {
			var s int32
			for h := 0; h < k; h++ {
				s += int32(a[i*k+h]) * int32(bt[j*k+h])
			}
			c[i*n+j] = s
		}
	}
	return c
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
