package ozakimetal

import (
	"errors"
	"fmt"
	"math"
	"math/rand"
	"sync"
	"testing"

	"github.com/go-blas/blas/ozaki"
)

// The probe is plain Go over a MatMul function, so it is tested on every OS
// against models of the failures it must catch.

func TestProbeAcceptsTheExactModel(t *testing.T) {
	if err := runProbe(Model{Kc: KC}.MatMul); err != nil {
		t.Fatal(err)
	}
}

func wantRefusal(t *testing.T, name string, err error) {
	t.Helper()
	if err == nil {
		t.Fatalf("%s: the probe accepted it", name)
	}
	if !errors.Is(err, ErrInexact) || !errors.Is(err, ozaki.ErrBackend) {
		t.Fatalf("%s: %v does not wrap both ErrInexact and ozaki.ErrBackend", name, err)
	}
}

func TestProbeRefusesAChunkOf1032(t *testing.T) {
	wantRefusal(t, "Kc=1032", runProbe(Model{Kc: 1032}.MatMul))
}

// roundHalf rounds a float32 to the nearest half-precision value (11 bits of
// significand), the rounding of a kernel that multiplies in half.
func roundHalf(f float32) float32 {
	b := math.Float32bits(f)
	b += 0x0FFF + (b>>13)&1
	return math.Float32frombits(b &^ 0x1FFF)
}

// A kernel that rounds each product in half precision: 127*127 = 16129 needs
// 14 bits. The random operands of the probe contain such products; the lying
// pattern (only +-2^14 and 1) does not.
func TestProbeRefusesProductsRoundedInHalf(t *testing.T) {
	mm := func(m, n, k int, a []int16, lda int, bt []int16, ldb int, c []int32, ldc int) error {
		for i := 0; i < m; i++ {
			for j := 0; j < n; j++ {
				var sum int32
				for h0 := 0; h0 < k; h0 += KC {
					var f float32
					for h := h0; h < min(h0+KC, k); h++ {
						f += roundHalf(float32(a[i*lda+h]) * float32(bt[j*ldb+h]))
					}
					sum += int32(f)
				}
				c[i*ldc+j] = sum
			}
		}
		return nil
	}
	wantRefusal(t, "half products", runProbe(mm))
	// and the lying pattern alone does not see it: that is why the probe has
	// random cases.
	a, bt := lyingPattern(3, 3, KC+1)
	c := make([]int32, 9)
	if err := mm(3, 3, KC+1, a, KC+1, bt, KC+1, c, 3); err != nil || !allEqual(c, wantLying(KC+1)) {
		t.Fatalf("the half-rounding model should be exact on the lying pattern: %v %v", err, c)
	}
}

// A device that is wrong in one call out of many, or reads another tile's
// scratch: the failure the hosted macOS runner showed in one run in two.
func TestProbeRefusesAnIntermittentFailure(t *testing.T) {
	// Per repetition the probe makes four calls: two lying cases (calls 1 and
	// 2 of each group) then two random ones (3 and 4). A swap of two entries
	// changes nothing in a lying case, whose entries are all equal.
	for _, tc := range []struct {
		name  string
		fault func(m, n int, c []int32)
		calls []int
	}{
		{"a tile reads zero", func(m, n int, c []int32) { c[0] = 0 }, []int{1, 2, 3, 4, 17, 32}},
		{"one entry off by one", func(m, n int, c []int32) { c[m*n-1]++ }, []int{1, 2, 3, 4, 17, 32}},
		{"two tiles swap", func(m, n int, c []int32) { c[0], c[8] = c[8], c[0] }, []int{3, 4, 19, 32}},
	} {
		for _, bad := range tc.calls {
			var calls int
			good := Model{Kc: KC}
			mm := func(m, n, k int, a []int16, lda int, bt []int16, ldb int, c []int32, ldc int) error {
				calls++
				if err := good.MatMul(m, n, k, a, lda, bt, ldb, c, ldc); err != nil {
					return err
				}
				if calls == bad {
					tc.fault(m, n, c)
				}
				return nil
			}
			wantRefusal(t, fmt.Sprintf("%s at call %d", tc.name, bad), runProbe(mm))
		}
	}
}

func TestProbeReportsAMatMulError(t *testing.T) {
	err := runProbe(func(int, int, int, []int16, int, []int16, int, []int32, int) error { return errInjected })
	if !errors.Is(err, errInjected) || errors.Is(err, ErrInexact) {
		t.Fatalf("runProbe = %v", err)
	}
}

func TestProbeCoversTheShapesItClaims(t *testing.T) {
	cases := probeCases(0)
	if len(cases) != 4 {
		t.Fatalf("%d cases", len(cases))
	}
	seen := map[[2]int]bool{}
	for _, p := range cases {
		seen[[2]int{p.m, p.n}] = true
		if p.m < blockDim+1 || p.n < blockDim+1 {
			t.Errorf("%s %dx%d is a single block", p.name, p.m, p.n)
		}
		if p.k <= KC {
			t.Errorf("%s k=%d does not cross a chunk", p.name, p.k)
		}
	}
	if !seen[[2]int{33, 33}] {
		t.Error("no 33 x 33 case: the one that failed on the paravirtual runner")
	}
	// Fresh operands per repetition.
	x, y := probeCases(0)[2], probeCases(1)[2]
	if x.a[0] == y.a[0] && x.a[1] == y.a[1] && x.a[2] == y.a[2] && x.a[3] == y.a[3] && x.a[4] == y.a[4] {
		t.Error("two repetitions drew the same operands")
	}
}

func TestExactMatMulIsTheCPUReference(t *testing.T) {
	r := rand.New(rand.NewSource(9))
	const m, n, k = 7, 5, 300
	a, bt := probeOperands(r, m*k), probeOperands(r, n*k)
	want := make([]int32, m*n)
	if err := (ozaki.CPU{}).MatMul(m, n, k, a, k, bt, k, want, n); err != nil {
		t.Fatal(err)
	}
	got := exactMatMul(m, n, k, a, bt)
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("entry %d: %d, CPU %d", i, got[i], want[i])
		}
	}
}

// Calls from several goroutines are serialised by the mutex; under -race this
// finds a shared buffer written by two calls at once.
func TestConcurrentMatMul(t *testing.T) {
	b := gpuOrSkip(t)
	var wg sync.WaitGroup
	errs := make(chan error, 8)
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			r := rand.New(rand.NewSource(int64(100 + g)))
			for i := 0; i < 10; i++ {
				if err := diffErr(b, r, 5+g*7, 9+i*3, 40+i*37); err != nil {
					errs <- err
					return
				}
			}
		}(g)
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Error(err)
	}
}
