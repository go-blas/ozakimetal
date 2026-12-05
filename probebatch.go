package ozakimetal

import (
	"fmt"
	"math"
	"math/rand"

	"github.com/go-blas/blas/ozaki"
)

// residuesFn is the signature of Residues; the probe takes it as a value so
// the tests run it on models and on deliberately broken ones, on every OS.
type residuesFn func(m, n, k int, a, bt []float64, ms []int64, res []uint16) error

// refResidues is the probe's reference, independent of the kernel's method:
// every entry is reduced with math.Mod (exact for any finite float64) and the
// products are accumulated modulo each modulus in uint64, so the exact integer
// sum is never formed and cannot overflow. a is m x k and bt is n x k.
func refResidues(m, n, k int, a, bt []float64, ms []int64) []uint16 {
	res := make([]uint16, len(ms)*m*n)
	ra, rb := make([]uint64, m*k), make([]uint64, n*k)
	for t, mod := range ms {
		fm := float64(mod)
		red := func(dst []uint64, src []float64) {
			for i, x := range src {
				r := math.Mod(x, fm)
				if r < 0 {
					r += fm
				}
				dst[i] = uint64(r)
			}
		}
		red(ra, a)
		red(rb, bt)
		for i := 0; i < m; i++ {
			for j := 0; j < n; j++ {
				var s uint64
				for h := 0; h < k; h++ {
					s = (s + ra[i*k+h]*rb[j*k+h]) % uint64(mod)
				}
				res[t*m*n+i*n+j] = uint16(s)
			}
		}
	}
	return res
}

// residueCase is one probe input.
type residueCase struct {
	name    string
	m, n, k int
	a, bt   []float64
	ms      []int64
}

// probeModuli is a set of moduli of the scheme's shape: 256 and odd numbers
// below it, pairwise coprime.
var probeModuli = []int64{256, 255, 253, 251, 247}

// residueProbeCases are the Residues checks:
//
//   - the Lambda-lying pattern (1024 products of 2^14 then 1) through the
//     float accumulator;
//   - a residue plane longer than one int32 chunk: k = 131080 entries of 128
//     (residue -128 mod 256) sum to 131080 * 2^14 > 2^31-1, so a kernel that
//     reduced its int32 tile only at the end would wrap;
//   - operands beyond 2^53 (entries M * 2^e up to 2^120), the path through the
//     table of powers of two, with negative entries;
//   - random small operands on ragged shapes crossing block and chunk edges.
func residueProbeCases(rep int) []residueCase {
	var out []residueCase
	{
		const m, n, k = blockDim + 1, 3, KC + 1
		a, bt := make([]float64, m*k), make([]float64, n*k)
		row := make([]float64, k)
		for h := range row {
			row[h] = 128
		}
		row[KC] = 1
		for i := 0; i < m; i++ {
			copy(a[i*k:], row)
		}
		for j := 0; j < n; j++ {
			copy(bt[j*k:], row)
		}
		out = append(out, residueCase{"lying", m, n, k, a, bt, probeModuli})
	}
	if rep == 0 {
		const m, n, k = 2, 2, 131080
		a, bt := make([]float64, m*k), make([]float64, n*k)
		for i := range a {
			a[i] = 128
		}
		for i := range bt {
			bt[i] = 128
		}
		out = append(out, residueCase{"long", m, n, k, a, bt, []int64{256, 255, 2, 3}})
	}
	r := rand.New(rand.NewSource(int64(rep) + 1))
	for _, s := range [][3]int{{blockDim + 1, 35, 2*KC + 52}, {40, 37, 129}} {
		m, n, k := s[0], s[1], s[2]
		a, bt := make([]float64, m*k), make([]float64, n*k)
		for _, v := range [][]float64{a, bt} {
			for i := range v {
				x := math.Ldexp(float64(r.Int63n(1<<53)|1<<52), r.Intn(68))
				if r.Intn(2) == 0 {
					x = float64(r.Intn(1<<16) - 1<<15)
				}
				if r.Intn(2) == 0 {
					x = -x
				}
				v[i] = x
			}
		}
		out = append(out, residueCase{"random", m, n, k, a, bt, probeModuli})
	}
	return out
}

// runResidueProbe returns nil when rf gives the reference residues on every
// case (probeReps repetitions), and an error wrapping ErrInexact and
// ozaki.ErrBackend otherwise, or rf's own error.
func runResidueProbe(rf residuesFn) error {
	for rep := 0; rep < probeReps; rep++ {
		for _, p := range residueProbeCases(rep) {
			got := make([]uint16, len(p.ms)*p.m*p.n)
			if err := rf(p.m, p.n, p.k, p.a, p.bt, p.ms, got); err != nil {
				return err
			}
			want := refResidues(p.m, p.n, p.k, p.a, p.bt, p.ms)
			for i, v := range got {
				if v != want[i] {
					t, rest := i/(p.m*p.n), i%(p.m*p.n)
					return fmt.Errorf("%w: %w: residue probe %q repetition %d, m=%d n=%d k=%d: modulus %d entry (%d,%d) is %d, exact value %d",
						ErrInexact, ozaki.ErrBackend, p.name, rep, p.m, p.n, p.k, p.ms[t], rest/p.n, rest%p.n, v, want[i])
				}
			}
		}
	}
	return nil
}
