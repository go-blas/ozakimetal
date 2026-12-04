package ozakimetal

import (
	"errors"
	"fmt"
	"math"
	"math/big"
	"math/rand"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/go-blas/blas/ozaki"
	"github.com/go-macos/metal"
)

// gpuOrSkip opens the backend, or skips with the reason: no Metal off macOS,
// no GPU, or a GPU (a hosted runner's virtualised one) with no SIMD-group
// matrix support. OZAKIMETAL_REQUIRE_GPU=1 turns the skip into a failure, so a
// machine that must have a GPU cannot silently skip.
func gpuOrSkip(t *testing.T) *Backend {
	t.Helper()
	b, err := Open()
	if err != nil {
		if os.Getenv("OZAKIMETAL_REQUIRE_GPU") == "1" {
			t.Fatalf("OZAKIMETAL_REQUIRE_GPU=1 but Open failed: %v", err)
		}
		// ErrInexact: the probe REFUSED this device (a virtualised hosted
		// runner's GPU that does not compute the contract exactly). That is
		// Open doing its job, not a failure of the package.
		if errors.Is(err, ErrUnsupported) || errors.Is(err, metal.ErrNoDevice) || errors.Is(err, ErrNoMatrixUnit) || errors.Is(err, ErrInexact) {
			t.Skipf("no usable Metal GPU: %v", err)
		}
		t.Fatalf("Open: %v", err)
	}
	t.Cleanup(b.Close)
	t.Logf("GPU %s, kernel %s", b.Device(), b.Name())
	return b
}

// gpuKernels returns one backend per kernel type that builds on this GPU (the
// half kernel and the float fallback), each with the given chunk and probe
// setting.
func gpuKernels(t *testing.T, kc int, probe bool) []*Backend {
	t.Helper()
	gpuOrSkip(t) // skip/fail policy in one place
	var out []*Backend
	for _, k := range []kind{kindHalf, kindFloat} {
		b, err := open(kc, k, probe)
		if err == nil && b == nil {
			t.Fatalf("kind %d: open returned neither a backend nor an error", k)
		}
		if err != nil {
			if k == kindFloat {
				if errors.Is(err, ErrInexact) && probe && kc == KC {
					t.Skipf("the float kernel was refused by the probe on this device: %v", err)
				}
				t.Fatalf("float kernel kc=%d: %v", kc, err)
			}
			t.Logf("half kernel kc=%d does not build or pass the probe: %v", kc, err)
			continue
		}
		t.Cleanup(b.Close)
		out = append(out, b)
	}
	return out
}

func randRes(r *rand.Rand, n int) []int16 {
	v := make([]int16, n)
	for i := range v {
		switch r.Intn(8) {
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

type matmuler interface {
	Name() string
	MatMul(m, n, k int, a []int16, lda int, bt []int16, ldb int, c []int32, ldc int) error
}

// diff runs be and the CPU reference on one random problem, with padded
// leading dimensions, and compares bit for bit.
func diff(t *testing.T, be matmuler, r *rand.Rand, m, n, k int) {
	t.Helper()
	if err := diffErr(be, r, m, n, k); err != nil {
		t.Fatal(err)
	}
}

// diffErr is diff returning its verdict, for goroutines other than the test's.
func diffErr(be matmuler, r *rand.Rand, m, n, k int) error {
	lda, ldb, ldc := k+r.Intn(3), k+r.Intn(3), n+r.Intn(3)
	a, bt := randRes(r, m*lda), randRes(r, n*ldb)
	got, want := make([]int32, m*ldc), make([]int32, m*ldc)
	if err := be.MatMul(m, n, k, a, lda, bt, ldb, got, ldc); err != nil {
		return fmt.Errorf("%s m=%d n=%d k=%d: %v", be.Name(), m, n, k, err)
	}
	if err := (ozaki.CPU{}).MatMul(m, n, k, a, lda, bt, ldb, want, ldc); err != nil {
		return err
	}
	for i := 0; i < m; i++ {
		if !slices.Equal(got[i*ldc:i*ldc+n], want[i*ldc:i*ldc+n]) {
			return fmt.Errorf("%s m=%d n=%d k=%d: row %d differs from ozaki.CPU", be.Name(), m, n, k, i)
		}
	}
	return nil
}

// T1: MatMul == CPU{} bit for bit, for m, n, k not multiples of 8.
func TestT1Differential(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	small := []int{1, 7, 8, 9, 31, 33, 65}
	ks := []int{1, 7, 8, 1023, 1024, 1025}
	run := func(t *testing.T, be matmuler) {
		for _, m := range small {
			for _, n := range small {
				for _, k := range ks {
					if m*n*k > 1<<21 && testing.Short() {
						continue
					}
					diff(t, be, r, m, n, k)
				}
			}
		}
		for _, mn := range []int{1, 9} {
			diff(t, be, r, mn, mn, MaxK)
		}
	}
	t.Run("model", func(t *testing.T) { run(t, Model{Kc: KC}) })
	t.Run("gpu", func(t *testing.T) {
		for _, b := range gpuKernels(t, KC, true) {
			t.Run(b.Name(), func(t *testing.T) { run(t, b) })
		}
	})
}

// exactLying is what an exact backend returns for the T2 pattern.
func lyingResult(t *testing.T, be matmuler, k int) (got []int32, want int32) {
	t.Helper()
	const m, n = 3, 5
	a, bt := lyingPattern(m, n, k)
	got = make([]int32, m*n)
	if err := be.MatMul(m, n, k, a, k, bt, k, got, n); err != nil {
		t.Fatal(err)
	}
	return got, wantLying(k)
}

func allEqual(c []int32, v int32) bool {
	for _, x := range c {
		if x != v {
			return false
		}
	}
	return true
}

// fullMagnitude is -128 * -128 at every term, k = MaxK: the largest sum the
// int32 accumulator can hold, MaxK * 2^14 = 2^31 - 2^14.
func fullMagnitude(t *testing.T, be matmuler) {
	t.Helper()
	const m, n = 9, 5
	k := MaxK
	a, bt := make([]int16, m*k), make([]int16, n*k)
	for i := range a {
		a[i] = -128
	}
	for i := range bt {
		bt[i] = -128
	}
	c := make([]int32, m*n)
	if err := be.MatMul(m, n, k, a, k, bt, k, c, n); err != nil {
		t.Fatal(err)
	}
	if want := int32(k * (1 << 14)); !allEqual(c, want) {
		t.Fatalf("%s: k=%d full magnitude gives %d, want %d", be.Name(), k, c[0], want)
	}
}

// T2: the Lambda-lying pattern. 1024 products of +2^14 then one product of 1:
// exact 2^24+1, which float32 rounds to 2^24.
func TestT2LambdaLying(t *testing.T) {
	t.Run("model-kc1024-exact", func(t *testing.T) {
		got, want := lyingResult(t, Model{Kc: KC}, KC+1)
		if !allEqual(got, want) || want != 1<<24+1 {
			t.Fatalf("got %d, want %d", got[0], want)
		}
		fullMagnitude(t, Model{Kc: KC})
	})
	// T2 must FAIL on a broken kernel: with a chunk of 1032 the 1025 terms are
	// one float32 accumulation.
	t.Run("model-kc1032-fails", func(t *testing.T) {
		got, want := lyingResult(t, Model{Kc: 1032}, KC+1)
		if allEqual(got, want) {
			t.Fatalf("the Kc=1032 model returned the exact %d: the test cannot catch a broken kernel", want)
		}
		if got[0] != 1<<24 {
			t.Fatalf("the Kc=1032 model returned %d, want the float32 rounding 2^24", got[0])
		}
	})
	t.Run("gpu-kc1024-exact", func(t *testing.T) {
		for _, b := range gpuKernels(t, KC, true) {
			got, want := lyingResult(t, b, KC+1)
			if !allEqual(got, want) {
				t.Fatalf("%s: got %d, want %d", b.Name(), got[0], want)
			}
			fullMagnitude(t, b)
		}
	})
	t.Run("gpu-kc1032-fails", func(t *testing.T) {
		for _, b := range gpuKernels(t, 1032, false) {
			got, want := lyingResult(t, b, KC+1)
			if allEqual(got, want) {
				t.Fatalf("%s built with a chunk of 1032 returned the exact %d: the test cannot catch a broken kernel", b.Name(), want)
			}
			t.Logf("%s with chunk 1032: %d instead of %d, as it must", b.Name(), got[0], want)
		}
	})
}

// T3: the self-probe refuses a kernel that is not exact.
func TestT3SelfProbeRefusesBrokenKernel(t *testing.T) {
	gpuOrSkip(t)
	for _, k := range []kind{kindHalf, kindFloat} {
		b, err := open(1032, k, true)
		if err == nil {
			b.Close()
			t.Fatalf("kind %d: Open accepted a kernel with chunk 1032", k)
		}
		if !errors.Is(err, ErrInexact) || !errors.Is(err, ozaki.ErrBackend) {
			t.Fatalf("kind %d: error %v does not wrap both ErrInexact and ozaki.ErrBackend", k, err)
		}
	}
}

// T3 on the probe's own pattern, off the GPU: the probe pattern is exact on
// the Kc=1024 model and inexact on the Kc=1032 one, so selfProbe's check is
// the right one.
func TestProbePatternDistinguishesTheModels(t *testing.T) {
	for _, k := range []int{KC + 1, 4 * KC} {
		good, want := lyingResult(t, Model{Kc: KC}, k)
		bad, _ := lyingResult(t, Model{Kc: 1032}, k)
		if !allEqual(good, want) {
			t.Fatalf("k=%d: the Kc=1024 model is inexact", k)
		}
		if k == KC+1 && allEqual(bad, want) {
			t.Fatalf("k=%d: the Kc=1032 model is exact", k)
		}
	}
	if wantLying(KC) != KC<<14 {
		t.Fatal("wantLying below the chunk")
	}
}

func TestOpenOffDarwin(t *testing.T) {
	b, err := Open()
	if err == nil {
		b.Close()
		return
	}
	if !errors.Is(err, ErrUnsupported) && !errors.Is(err, metal.ErrNoDevice) && !errors.Is(err, ErrNoMatrixUnit) {
		t.Fatalf("Open failed with an error that is none of the documented ones: %v", err)
	}
}

func bitsEqual(x, y []float64) int {
	for i := range x {
		if math.Float64bits(x[i]) != math.Float64bits(y[i]) {
			return i
		}
	}
	return -1
}

func randMat(r *rand.Rand, n int) []float64 {
	v := make([]float64, n)
	for i := range v {
		v[i] = r.NormFloat64() * math.Pow(2, float64(r.Intn(5)-2))
	}
	return v
}

// T4: ozaki.Gemm with the backend == Gemm with CPU{}, bit for bit.
func TestT4GemmEqualsCPU(t *testing.T) {
	r := rand.New(rand.NewSource(4))
	cases := [][3]int{{1, 1, 1}, {5, 4, 9}, {33, 17, 1100}, {40, 31, 2500}}
	run := func(t *testing.T, be ozaki.Backend, cases [][3]int) {
		for _, c := range cases {
			m, n, k := c[0], c[1], c[2]
			a, b := randMat(r, m*k), randMat(r, k*n)
			got, want := make([]float64, m*n), make([]float64, m*n)
			if err := ozaki.Gemm(m, n, k, a, m, b, k, got, m, &ozaki.Options{Backend: be}); err != nil {
				t.Fatal(err)
			}
			if err := ozaki.Gemm(m, n, k, a, m, b, k, want, m, &ozaki.Options{Backend: ozaki.CPU{}}); err != nil {
				t.Fatal(err)
			}
			if i := bitsEqual(got, want); i >= 0 {
				t.Fatalf("%s m=%d n=%d k=%d: entry %d is %v, CPU gives %v", be.Name(), m, n, k, i, got[i], want[i])
			}
		}
	}
	// k = 140000 is above MaxK: ozaki.Gemm cuts K into chunks of
	// Lambda/rho^2 = 133144 for an odd modulus (rho = 127), and the backend
	// must take them.
	bigK := [3]int{2, 2, 140000}
	t.Run("model", func(t *testing.T) { run(t, Model{Kc: KC}, append(cases[:3:3], bigK)) })
	t.Run("gpu", func(t *testing.T) {
		for _, b := range gpuKernels(t, KC, true) {
			t.Run(b.Name(), func(t *testing.T) { run(t, b, append(cases[:4:4], bigK, [3]int{130, 97, 300})) })
		}
	})
}

// The scheme's bound (doc.go of ozaki) against an extended-precision oracle:
// |Chat - AB| <= (1+u) E + u |AB| with E from the row and column norms.
func TestGemmErrorBound(t *testing.T) {
	r := rand.New(rand.NewSource(5))
	const m, n, k = 12, 11, 700
	a, b := randMat(r, m*k), randMat(r, k*n)
	run := func(t *testing.T, be ozaki.Backend) {
		opt := &ozaki.Options{Backend: be}
		h, err := ozaki.ScaleBits(opt)
		if err != nil {
			t.Fatal(err)
		}
		c := make([]float64, m*n)
		if err := ozaki.Gemm(m, n, k, a, m, b, k, c, m, opt); err != nil {
			t.Fatal(err)
		}
		tau := math.Ldexp(1, 1-h) * (1 + math.Ldexp(1, -19))
		const u = 0x1p-53
		for i := 0; i < m; i++ {
			for j := 0; j < n; j++ {
				exact := new(big.Float).SetPrec(400)
				var a1, a2, b1, b2 float64
				for h := 0; h < k; h++ {
					x, y := a[i+h*m], b[h+j*k]
					exact.Add(exact, new(big.Float).SetPrec(400).Mul(big.NewFloat(x), big.NewFloat(y)))
					a1, a2, b1, b2 = a1+math.Abs(x), a2+x*x, b1+math.Abs(y), b2+y*y
				}
				a2, b2 = math.Sqrt(a2), math.Sqrt(b2)
				E := tau * (a1*b2 + a2*b1 + float64(k)*tau*a2*b2)
				ex, _ := exact.Float64()
				err := new(big.Float).SetPrec(400).Sub(big.NewFloat(c[i+j*m]), exact)
				e, _ := err.Float64()
				if bound := (1+u)*E + u*math.Abs(ex); math.Abs(e) > bound*(1+1e-9) {
					t.Fatalf("(%d,%d): error %g above the bound %g", i, j, e, bound)
				}
			}
		}
	}
	t.Run("model", func(t *testing.T) { run(t, Model{Kc: KC}) })
	t.Run("gpu", func(t *testing.T) { run(t, gpuOrSkip(t)) })
}

// expectRefusals checks that be refuses every malformed call. It runs on the
// model on every OS and on the GPU backend, so the validation shared by both
// (validate.go) is tested everywhere.
func expectRefusals(t *testing.T, be matmuler) {
	t.Helper()
	ok16 := make([]int16, 64)
	c := make([]int32, 64)
	neg := make([]int16, MaxK+1) // every residue -128: k*2^14 = 2^31 at k = MaxK+1
	for i := range neg {
		neg[i] = -128
	}
	big127 := make([]int16, lambda/(127*127)+1) // k = 133145, residues 127
	for i := range big127 {
		big127[i] = 127
	}
	cases := []struct {
		name string
		call func() error
	}{
		{"negative m", func() error { return be.MatMul(-1, 1, 1, ok16, 1, ok16, 1, c, 1) }},
		{"negative n", func() error { return be.MatMul(1, -1, 1, ok16, 1, ok16, 1, c, 1) }},
		{"negative k", func() error { return be.MatMul(1, 1, -1, ok16, 1, ok16, 1, c, 1) }},
		{"short lda", func() error { return be.MatMul(1, 1, 4, ok16, 3, ok16, 4, c, 1) }},
		{"short ldb", func() error { return be.MatMul(1, 1, 4, ok16, 4, ok16, 3, c, 1) }},
		{"short ldc", func() error { return be.MatMul(1, 3, 1, ok16, 1, ok16, 1, c, 2) }},
		{"zero ldc", func() error { return be.MatMul(2, 1, 1, ok16, 1, ok16, 1, c, 0) }},
		{"short a", func() error { return be.MatMul(9, 1, 8, ok16, 8, ok16, 8, c, 1) }},
		{"short bt", func() error { return be.MatMul(1, 9, 8, ok16, 8, ok16, 8, c, 9) }},
		{"short c", func() error { return be.MatMul(9, 9, 1, ok16, 1, ok16, 1, c[:10], 9) }},
		{"span overflows an int", func() error { return be.MatMul(math.MaxInt/2, 1, 4, ok16, 8, ok16, 4, c, 1) }},
		{"entry 128 in a", func() error { x := []int16{128}; return be.MatMul(1, 1, 1, x, 1, ok16, 1, c, 1) }},
		{"entry -129 in bt", func() error { x := []int16{-129}; return be.MatMul(1, 1, 1, ok16, 1, x, 1, c, 1) }},
		{"entry 32767", func() error { x := []int16{32767}; return be.MatMul(1, 1, 1, x, 1, ok16, 1, c, 1) }},
		{"entry -32768", func() error { x := []int16{-32768}; return be.MatMul(1, 1, 1, ok16, 1, x, 1, c, 1) }},
		{"sum above int32 at k = MaxK+1", func() error { return be.MatMul(1, 1, MaxK+1, neg, MaxK+1, neg, MaxK+1, c, 1) }},
		{"sum above int32 with residues 127", func() error {
			return be.MatMul(1, 1, len(big127), big127, len(big127), big127, len(big127), c, 1)
		}},
	}
	for _, tc := range cases {
		// A panic after a removed check is reported as a failure of THIS
		// assertion, not as a crash of the suite.
		func() {
			defer func() {
				if r := recover(); r != nil {
					t.Errorf("%s: panicked instead of returning an error: %v", tc.name, r)
				}
			}()
			if err := tc.call(); err == nil {
				t.Errorf("%s: no error", tc.name)
			}
		}()
	}
	// What is valid: empty problems, k = 0 (the result is zero), and the whole
	// of [-128, 127].
	for i := range c {
		c[i] = 7
	}
	if err := be.MatMul(2, 3, 0, nil, 0, nil, 0, c, 3); err != nil || c[0] != 0 || c[5] != 0 || c[6] != 7 {
		t.Fatalf("k=0: %v %v", err, c[:7])
	}
	if err := be.MatMul(0, 3, 4, nil, 4, ok16, 4, c, 3); err != nil {
		t.Fatal(err)
	}
	if err := be.MatMul(3, 0, 4, ok16, 4, nil, 4, c, 3); err != nil {
		t.Fatal(err)
	}
}

func TestMatMulRefusesBadArguments(t *testing.T) {
	t.Run("model", func(t *testing.T) { expectRefusals(t, Model{Kc: KC}) })
	t.Run("gpu", func(t *testing.T) {
		for _, b := range gpuKernels(t, KC, true) {
			t.Run(b.Name(), func(t *testing.T) { expectRefusals(t, b) })
		}
	})
}

// The bound the contract states, k * rho_a * rho_b <= Lambda, with rho = 127:
// ozaki.Gemm cuts K at 133144 for an odd modulus, and MatMul must take it.
func TestLargeKWithSmallResidues(t *testing.T) {
	const kOK = lambda / (127 * 127) // 133144
	run := func(t *testing.T, be matmuler) {
		const m, n = 3, 2
		a, bt := make([]int16, m*kOK), make([]int16, n*kOK)
		for i := range a {
			a[i] = 127
			if i/kOK == 1 {
				a[i] = -127
			}
		}
		for i := range bt {
			bt[i] = 127
			if i/kOK == 1 {
				bt[i] = -127
			}
		}
		c := make([]int32, m*n)
		if err := be.MatMul(m, n, kOK, a, kOK, bt, kOK, c, n); err != nil {
			t.Fatal(err)
		}
		const mag = kOK * 127 * 127
		for i := 0; i < m; i++ {
			for j := 0; j < n; j++ {
				want := int32(mag)
				if (i == 1) != (j == 1) {
					want = -mag
				}
				if c[i*n+j] != want {
					t.Fatalf("%s: c[%d][%d] = %d, want %d", be.Name(), i, j, c[i*n+j], want)
				}
			}
		}
	}
	t.Run("model", func(t *testing.T) { run(t, Model{Kc: KC}) })
	t.Run("gpu", func(t *testing.T) {
		for _, b := range gpuKernels(t, KC, true) {
			t.Run(b.Name(), func(t *testing.T) { run(t, b) })
		}
	})
}

func TestCheckSum(t *testing.T) {
	for _, tc := range []struct {
		k        int64 // int64: 1<<40 and lambda+1 do not fit an int on a 32-bit platform
		maxA, mb int32
		ok       bool
	}{
		{MaxK, 128, 128, true},
		{MaxK + 1, 128, 128, false},
		{lambda / (127 * 127), 127, 127, true},
		{lambda/(127*127) + 1, 127, 127, false},
		{1 << 40, 0, 128, true}, // an all-zero operand cannot overflow
		{1 << 40, 128, 0, true},
		{1 << 40, 1, 1, false},
		{lambda, 1, 1, true},
		{lambda + 1, 1, 1, false},
	} {
		if int64(int(tc.k)) != tc.k {
			continue // a k that is not an int cannot be passed
		}
		if err := checkSum(int(tc.k), tc.maxA, tc.mb); (err == nil) != tc.ok {
			t.Errorf("checkSum(%d, %d, %d) = %v, want ok=%v", tc.k, tc.maxA, tc.mb, err, tc.ok)
		}
	}
}

func TestScan(t *testing.T) {
	for _, tc := range []struct {
		src  []int16
		want int32
		ok   bool
	}{
		{[]int16{0, 0}, 0, true},
		{[]int16{3, -5}, 5, true},
		{[]int16{127, 3}, 127, true},
		{[]int16{-128, 3}, 128, true},
		{[]int16{128}, 0, false},
		{[]int16{-129}, 0, false},
		{[]int16{-32768}, 0, false},
	} {
		got, err := scan(tc.src, len(tc.src), 1, len(tc.src))
		if (err == nil) != tc.ok || (tc.ok && got != tc.want) {
			t.Errorf("scan(%v) = %d, %v, want %d ok=%v", tc.src, got, err, tc.want, tc.ok)
		}
	}
}

func TestMatMulLifecycle(t *testing.T) {
	b := gpuOrSkip(t)
	ok16 := make([]int16, 64)
	c := make([]int32, 64)
	// k = 0 launches no kernel.
	for i := range c {
		c[i] = 7
	}
	b.ResetStats()
	if err := b.MatMul(2, 3, 0, nil, 0, nil, 0, c, 3); err != nil || c[0] != 0 || c[5] != 0 {
		t.Fatalf("k=0: %v %v", err, c[:6])
	}
	if s := b.Stats(); s.Calls != 0 {
		t.Fatalf("k=0 launched a kernel: %+v", s)
	}
	if err := b.MatMul(0, 3, 4, nil, 4, ok16, 4, c, 3); err != nil {
		t.Fatal(err)
	}
	if b.Lambda() != 1<<31-1 || b.InputBits() != 8 || b.Name() == "" {
		t.Fatal("contract")
	}
	b.ResetStats()
	if err := b.MatMul(2, 2, 8, ok16, 8, ok16, 8, c, 2); err != nil {
		t.Fatal(err)
	}
	if s := b.Stats(); s.Calls != 1 || s.Kernel <= 0 {
		t.Fatalf("stats %+v", s)
	}
	b.Close()
	if err := b.MatMul(1, 1, 1, ok16, 1, ok16, 1, c, 1); !errors.Is(err, ErrClosed) {
		t.Fatalf("a closed backend: %v", err)
	}
	b.Close() // twice is harmless
	if b.Device() == "" {
		t.Fatal("Device is empty after Close")
	}
}

func TestModelRefusesAChunkBelowOne(t *testing.T) {
	x := make([]int16, 4)
	for _, kc := range []int{0, -3} {
		if err := (Model{Kc: kc}).MatMul(1, 1, 4, x, 4, x, 4, make([]int32, 1), 1); err == nil {
			t.Fatalf("Kc=%d accepted", kc)
		}
	}
	if got := (Model{Kc: 8}).Name(); got != "model-fp32acc-kc8" {
		t.Fatal(got)
	}
	if (Model{Kc: 8}).Lambda() != 1<<31-1 || (Model{Kc: 8}).InputBits() != 8 {
		t.Fatal("contract")
	}
}

func TestHalfBitsRoundTrip(t *testing.T) {
	for v := -128; v <= 127; v++ {
		h := halfTab[v+128]
		sign := 1.0
		if h&0x8000 != 0 {
			sign = -1
		}
		e, man := int(h>>10)&31, float64(h&1023)
		var got float64
		if e == 0 {
			got = 0
			if man != 0 {
				t.Fatalf("%d: subnormal", v)
			}
		} else {
			got = sign * math.Ldexp(1+man/1024, e-15)
		}
		if got != float64(v) {
			t.Fatalf("half(%d) decodes to %v", v, got)
		}
		if math.Float32frombits(floatTab[v+128]) != float32(v) {
			t.Fatalf("float(%d)", v)
		}
	}
}

func TestSourceCarriesItsParameters(t *testing.T) {
	s := source("half", 1032)
	for _, want := range []string{"device const half *A", "1032", "simdgroup_matrix<half,8,8>"} {
		if !contains(s, want) {
			t.Errorf("kernel source lacks %q", want)
		}
	}
	if contains(s, "KCHUNK") || contains(s, "TYPE") {
		t.Error("a macro is left in the kernel source")
	}
}

func contains(s, sub string) bool { return strings.Contains(s, sub) }
