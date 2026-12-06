package ozakimetal

import (
	"errors"
	"math"
	"math/rand"
	"os"
	"slices"
	"testing"

	"github.com/go-blas/blas/ozaki"
	"github.com/go-macos/metal"
)

func gpuBatchOrSkip(t *testing.T) *Batch {
	t.Helper()
	b, err := OpenBatch()
	if err != nil {
		if os.Getenv("OZAKIMETAL_REQUIRE_GPU") == "1" {
			t.Fatalf("OZAKIMETAL_REQUIRE_GPU=1 but OpenBatch failed: %v", err)
		}
		// Skip only when the plain Backend is refused too: a device the plain
		// kernel accepts but the batch kernels or their probe refuse is a
		// failure of this package, not a missing GPU.
		if plain, perr := Open(); perr == nil {
			plain.Close()
			t.Fatalf("the plain Backend opens but OpenBatch failed: %v", err)
		} else if errors.Is(perr, ErrUnsupported) || errors.Is(perr, metal.ErrNoDevice) || errors.Is(perr, ErrNoMatrixUnit) || errors.Is(perr, ErrInexact) {
			t.Skipf("no usable Metal GPU: %v", perr)
		}
		t.Fatalf("OpenBatch: %v", err)
	}
	t.Cleanup(b.Close)
	return b
}

// The probe's own machinery, on every OS: the reference accepts itself and a
// deliberately broken Residues is caught and classified.
func TestResidueProbeCatchesAWrongBackend(t *testing.T) {
	good := func(m, n, k int, a, bt []float64, ms []int64, res []uint16) error {
		copy(res, refResidues(m, n, k, a, bt, ms))
		return nil
	}
	if err := runResidueProbe(good); err != nil {
		t.Fatalf("reference refused: %v", err)
	}
	bad := func(m, n, k int, a, bt []float64, ms []int64, res []uint16) error {
		copy(res, refResidues(m, n, k, a, bt, ms))
		res[len(res)-1]++
		return nil
	}
	err := runResidueProbe(bad)
	if !errors.Is(err, ErrInexact) || !errors.Is(err, ozaki.ErrBackend) {
		t.Errorf("err = %v", err)
	}
	boom := errors.New("boom")
	if err := runResidueProbe(func(int, int, int, []float64, []float64, []int64, []uint16) error { return boom }); !errors.Is(err, boom) {
		t.Errorf("err = %v", err)
	}
}

// refResidues agrees with ozaki's own CPU batch on the probe cases.
func TestRefResiduesMatchCPUBatch(t *testing.T) {
	for _, p := range residueProbeCases(0) {
		if p.k > 5000 {
			continue
		}
		got := make([]uint16, len(p.ms)*p.m*p.n)
		if err := (ozaki.CPUBatch{}).Residues(p.m, p.n, p.k, p.a, p.bt, p.ms, got); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(got, refResidues(p.m, p.n, p.k, p.a, p.bt, p.ms)) {
			t.Errorf("%s: probe reference differs from ozaki.CPUBatch", p.name)
		}
	}
}

func randOperand(r *rand.Rand, n int, wide bool) []float64 {
	v := make([]float64, n)
	for i := range v {
		x := float64(r.Intn(1<<16) - 1<<15)
		if wide && r.Intn(3) == 0 {
			x = math.Ldexp(float64(r.Int63n(1<<53)|1<<52), r.Intn(300))
			if r.Intn(2) == 0 {
				x = -x
			}
		}
		v[i] = x
	}
	return v
}

func TestResiduesEqualsCPUBatch(t *testing.T) {
	b := gpuBatchOrSkip(t)
	r := rand.New(rand.NewSource(7))
	shapes := [][3]int{{1, 1, 1}, {3, 5, 7}, {31, 33, 9}, {33, 31, 1025}, {64, 64, 1024}, {40, 70, 2100}, {2, 2, 9000}}
	modSets := [][]int64{{256}, {2}, {255, 253, 251}, {256, 255, 253, 251, 247, 3, 2, 7}}
	if testing.Short() { // the repeated CI lane runs this 50 times
		shapes = shapes[:4]
	}
	for _, s := range shapes {
		for _, ms := range modSets {
			for _, wide := range []bool{false, true} {
				m, n, k := s[0], s[1], s[2]
				a, bt := randOperand(r, m*k, wide), randOperand(r, n*k, wide)
				want := make([]uint16, len(ms)*m*n)
				got := make([]uint16, len(want))
				if err := (ozaki.CPUBatch{}).Residues(m, n, k, a, bt, ms, want); err != nil {
					t.Fatal(err)
				}
				if err := b.Residues(m, n, k, a, bt, ms, got); err != nil {
					t.Fatalf("%v: %v", s, err)
				}
				if !slices.Equal(got, want) {
					t.Errorf("shape %v moduli %v wide=%v: GPU residues differ from CPUBatch", s, ms, wide)
				}
			}
		}
	}
}

// Gemm through the batch backend is bit-identical to Gemm through the plain one.
func TestGemmBatchEqualsPlain(t *testing.T) {
	bt := gpuBatchOrSkip(t)
	r := rand.New(rand.NewSource(11))
	for _, mods := range []int{0, 16, 24} {
		shapes := [][3]int{{5, 7, 9}, {33, 35, 300}, {64, 40, 1100}}
		if testing.Short() { // the repeated CI lane runs this 50 times
			shapes = shapes[:2]
		}
		for _, s := range shapes {
			m, n, k := s[0], s[1], s[2]
			a, b := make([]float64, m*k), make([]float64, k*n)
			for i := range a {
				a[i] = r.NormFloat64() * 1e3
			}
			for i := range b {
				b[i] = r.NormFloat64() * 1e-2
			}
			c1, c2 := make([]float64, m*n), make([]float64, m*n)
			if err := ozaki.Gemm(m, n, k, a, m, b, k, c1, m, &ozaki.Options{Moduli: mods, Backend: bt}); err != nil {
				t.Fatalf("batch %v: %v", s, err)
			}
			if err := ozaki.Gemm(m, n, k, a, m, b, k, c2, m, &ozaki.Options{Moduli: mods, Backend: bt.Backend}); err != nil {
				t.Fatalf("plain %v: %v", s, err)
			}
			for i := range c1 {
				if math.Float64bits(c1[i]) != math.Float64bits(c2[i]) {
					t.Fatalf("moduli %d shape %v: element %d differs: %v vs %v", mods, s, i, c1[i], c2[i])
				}
			}
		}
	}
}

// Residues is one call per Gemm.
type countingBatch struct {
	*Batch
	calls int
}

func (c *countingBatch) Residues(m, n, k int, a, bt []float64, ms []int64, res []uint16) error {
	c.calls++
	return c.Batch.Residues(m, n, k, a, bt, ms, res)
}

func TestGemmCallsResiduesOnce(t *testing.T) {
	c := &countingBatch{Batch: gpuBatchOrSkip(t)}
	const m, n, k = 20, 20, 50
	a, b, out := make([]float64, m*k), make([]float64, k*n), make([]float64, m*n)
	for i := range a {
		a[i] = float64(i%7) + 0.5
	}
	for i := range b {
		b[i] = float64(i%5) - 1.5
	}
	if err := ozaki.Gemm(m, n, k, a, m, b, k, out, m, &ozaki.Options{Backend: c}); err != nil {
		t.Fatal(err)
	}
	if c.calls != 1 {
		t.Errorf("Residues called %d times", c.calls)
	}
}

func TestBatchPlainMatMulStillWorks(t *testing.T) {
	b := gpuBatchOrSkip(t)
	if b.Name() != b.Backend.Name()+"-batch" {
		t.Errorf("name %q", b.Name())
	}
	var _ ozaki.Backend = b.Backend
	const m, n, k = 9, 11, 13
	a, bb := make([]int16, m*k), make([]int16, n*k)
	for i := range a {
		a[i] = int16(i%17 - 8)
	}
	for i := range bb {
		bb[i] = int16(i%13 - 6)
	}
	x, y := make([]int32, m*n), make([]int32, m*n)
	if err := b.MatMul(m, n, k, a, k, bb, k, x, n); err != nil {
		t.Fatal(err)
	}
	if err := (ozaki.CPU{}).MatMul(m, n, k, a, k, bb, k, y, n); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(x, y) {
		t.Error("MatMul differs from CPU")
	}
}

func TestBatchRefusalsOnDevice(t *testing.T) {
	b := gpuBatchOrSkip(t)
	res := make([]uint16, 1)
	for name, tc := range map[string]struct {
		a, bt []float64
		ms    []int64
	}{
		"NaN":      {[]float64{math.NaN()}, []float64{1}, []int64{255}},
		"Inf":      {[]float64{1}, []float64{math.Inf(1)}, []int64{255}},
		"fraction": {[]float64{0.5}, []float64{1}, []int64{255}},
		"modulus":  {[]float64{1}, []float64{1}, []int64{257}},
		"none":     {[]float64{1}, []float64{1}, nil},
	} {
		res[0] = 0xbeef
		err := b.Residues(1, 1, 1, tc.a, tc.bt, tc.ms, res)
		if !errors.Is(err, ozaki.ErrArg) {
			t.Errorf("%s: err = %v", name, err)
		}
		if name != "none" && res[0] != 0xbeef {
			t.Errorf("%s: refusal wrote the result", name)
		}
	}
	if err := b.Residues(1, 1, math.MaxInt, nil, nil, []int64{255}, res); !errors.Is(err, ozaki.ErrArg) {
		t.Errorf("lengths: %v", err)
	}
	// moduli are not corrupted
	ms := []int64{255, 253}
	keep := slices.Clone(ms)
	out := make([]uint16, 2)
	if err := b.Residues(1, 1, 1, []float64{3}, []float64{4}, ms, out); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(ms, keep) || out[0] != 12 || out[1] != 12 {
		t.Errorf("ms %v out %v", ms, out)
	}
	// empty products clear the result
	out[0], out[1] = 9, 9
	if err := b.Residues(1, 1, 0, nil, nil, ms, out); err != nil || out[0] != 0 || out[1] != 0 {
		t.Errorf("k=0: %v %v", err, out)
	}
}

func TestBatchClosed(t *testing.T) {
	b := gpuBatchOrSkip(t)
	b.Close()
	if err := b.Residues(1, 1, 1, []float64{1}, []float64{1}, []int64{255}, make([]uint16, 1)); !errors.Is(err, ErrClosed) {
		t.Errorf("err = %v", err)
	}
	b.Close() // idempotent
}
