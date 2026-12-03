package main

import (
	"bytes"
	"errors"
	"runtime"
	"strings"
	"testing"

	"github.com/go-blas/blas/ozaki"
	"github.com/go-blas/ozakimetal"
)

// cpuRef is a column-major reference dgemm for the table tests.
func cpuRef(n int, a, b, c []float64) error {
	for j := 0; j < n; j++ {
		for i := 0; i < n; i++ {
			var s float64
			for h := 0; h < n; h++ {
				s += a[i+h*n] * b[h+j*n]
			}
			c[i+j*n] = s
		}
	}
	return nil
}

func TestTableOnTheModel(t *testing.T) {
	var out bytes.Buffer
	cfg := config{sizes: []int{16, 33}, moduli: []int{14}, rounds: 3}
	calls := 0
	err := table(&out, cfg, cpuRef, ozakimetal.Model{Kc: ozakimetal.KC},
		func() ozakimetal.Stats { calls++; return ozakimetal.Stats{} }, func() {})
	if err != nil {
		t.Fatal(err)
	}
	s := out.String()
	for _, want := range []string{"ozaki ms", "accel ms", "phases of the Metal path", "    16     14", "    33     14"} {
		if !strings.Contains(s, want) {
			t.Errorf("output lacks %q:\n%s", want, s)
		}
	}
	if calls != 2*3 {
		t.Errorf("stats read %d times, want one per timed round", calls)
	}
}

func TestTableReportsAGemmError(t *testing.T) {
	cfg := config{sizes: []int{8}, moduli: []int{99}, rounds: 1} // 99 moduli is out of range
	err := table(&bytes.Buffer{}, cfg, cpuRef, ozakimetal.Model{Kc: ozakimetal.KC},
		func() ozakimetal.Stats { return ozakimetal.Stats{} }, func() {})
	if !errors.Is(err, ozaki.ErrArg) {
		t.Fatalf("err = %v", err)
	}
}

func TestIntsRefusesGarbage(t *testing.T) {
	for _, s := range []string{"", "a", "0", "-4", "1,,2"} {
		if _, err := ints(s); err == nil {
			t.Errorf("ints(%q) accepted", s)
		}
	}
	if v, err := ints("512, 1024"); err != nil || len(v) != 2 || v[1] != 1024 {
		t.Fatalf("ints = %v, %v", v, err)
	}
}

func TestRunRefusesUnderLoad(t *testing.T) {
	oldRef, oldLoad := openRef, loadAvg
	defer func() { openRef, loadAvg = oldRef, oldLoad }()
	openRef = func() (gemmer, error) { return cpuRef, nil }
	loadAvg = func() (float64, error) { return 9.5, nil }
	err := run(&bytes.Buffer{}, config{sizes: []int{8}, moduli: []int{14}, rounds: 1, maxLoad: 8})
	if err == nil || !strings.Contains(err.Error(), "defer") {
		t.Fatalf("run under load = %v", err)
	}
}

var errInjected = errors.New("injected failure")

// seams makes the platform seams succeed, for one test; the test overrides
// the one it exercises.
func seams(t *testing.T) {
	t.Helper()
	oldRef, oldLoad, oldSet, oldOpen := openRef, loadAvg, setenv, openBackend
	t.Cleanup(func() { openRef, loadAvg, setenv, openBackend = oldRef, oldLoad, oldSet, oldOpen })
	openRef = func() (gemmer, error) { return cpuRef, nil }
	loadAvg = func() (float64, error) { return 0.5, nil }
	setenv = func(string, string) error { return nil }
	openBackend = func() (*ozakimetal.Backend, error) { return nil, errInjected }
}

func mustFail(t *testing.T, want string, err error) {
	t.Helper()
	if err == nil || !strings.Contains(err.Error(), want) {
		t.Fatalf("err = %v, want one containing %q", err, want)
	}
}

func TestRunWithoutAccelerate(t *testing.T) {
	seams(t)
	for _, c := range []struct{ ref, load bool }{{false, true}, {true, false}, {false, false}} {
		openRef, loadAvg = nil, nil
		if c.ref {
			openRef = func() (gemmer, error) { return cpuRef, nil }
		}
		if c.load {
			loadAvg = func() (float64, error) { return 0, nil }
		}
		func() {
			defer func() {
				if r := recover(); r != nil {
					t.Errorf("ref=%v load=%v: panicked: %v", c.ref, c.load, r)
				}
			}()
			if err := run(&bytes.Buffer{}, config{}); !errors.Is(err, errNoRef) {
				t.Errorf("ref=%v load=%v: err = %v", c.ref, c.load, err)
			}
		}()
	}
}

func TestRunReportsEachSetupFailure(t *testing.T) {
	seams(t)
	// Each stage fails with its own error; the later stages fail with errInjected,
	// so a stage that ignored its error would be seen.
	cfg := config{sizes: []int{8}, moduli: []int{14}, rounds: 1, maxLoad: 8}
	errLoad, errRef, errSetenv := errors.New("load"), errors.New("ref"), errors.New("setenv")
	loadAvg = func() (float64, error) { return 0, errLoad }
	if err := run(&bytes.Buffer{}, cfg); !errors.Is(err, errLoad) {
		t.Fatalf("load failure: %v", err)
	}
	seams(t)
	openRef = func() (gemmer, error) { return nil, errRef }
	if err := run(&bytes.Buffer{}, cfg); !errors.Is(err, errRef) {
		t.Fatalf("reference failure: %v", err)
	}
	seams(t)
	if err := run(&bytes.Buffer{}, cfg); !errors.Is(err, errInjected) { // the backend seam fails
		t.Fatalf("backend failure: %v", err)
	}
	seams(t)
	setenv = func(string, string) error { return errSetenv }
	cfg.single = true
	if err := run(&bytes.Buffer{}, cfg); !errors.Is(err, errSetenv) {
		t.Fatalf("setenv failure: %v", err)
	}
}

func TestSingleCoreSetsTheEnvironmentAndGOMAXPROCS(t *testing.T) {
	seams(t)
	var key, val string
	setenv = func(k, v string) error { key, val = k, v; return errInjected }
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(0))
	_ = run(&bytes.Buffer{}, config{single: true, maxLoad: 8})
	if key != "VECLIB_MAXIMUM_THREADS" || val != "1" {
		t.Fatalf("setenv(%q, %q)", key, val)
	}
	seams(t)
	runtime.GOMAXPROCS(2)
	_ = run(&bytes.Buffer{}, config{single: true, maxLoad: 8})
	if got := runtime.GOMAXPROCS(0); got != 1 {
		t.Fatalf("GOMAXPROCS = %d after --single", got)
	}
}

func TestRootCmdRefusesBadFlags(t *testing.T) {
	for _, c := range []struct {
		args []string
		want string
	}{
		{[]string{"--sizes", "x"}, `"x" is not a positive integer`},
		{[]string{"--moduli", "0"}, `"0" is not a positive integer`},
		{[]string{"--rounds", "0"}, "--rounds must be at least 1"},
		{[]string{"extra"}, "unknown command"},
	} {
		seams(t)
		cmd := RootCmd()
		cmd.SetArgs(c.args)
		cmd.SetOut(&bytes.Buffer{})
		cmd.SetErr(&bytes.Buffer{})
		mustFail(t, c.want, cmd.Execute())
	}
}

// failingBackend runs the model and fails from the n-th MatMul on.
type failingBackend struct {
	ozakimetal.Model
	left int
}

func (f *failingBackend) MatMul(m, n, k int, a []int16, lda int, bt []int16, ldb int, c []int32, ldc int) error {
	if f.left--; f.left < 0 {
		return errInjected
	}
	return f.Model.MatMul(m, n, k, a, lda, bt, ldb, c, ldc)
}

func TestTableReportsEveryFailurePoint(t *testing.T) {
	cfg := config{sizes: []int{8}, moduli: []int{14}, rounds: 1}
	stats := func() ozakimetal.Stats { return ozakimetal.Stats{} }
	for left := 0; left <= 14; left += 14 { // the warm-up Gemm, then the timed one
		be := &failingBackend{Model: ozakimetal.Model{Kc: ozakimetal.KC}, left: left}
		err := table(&bytes.Buffer{}, cfg, cpuRef, be, stats, func() {})
		if !errors.Is(err, errInjected) {
			t.Errorf("left=%d: err = %v", left, err)
			continue
		}
		// Only the warm-up Gemm names its size and moduli.
		if warm := strings.Contains(err.Error(), "moduli=14"); warm != (left == 0) {
			t.Errorf("left=%d: err = %v", left, err)
		}
	}
	for fail := 1; fail <= 2; fail++ { // the reference: first call, then the timed one
		var n int
		ref := func(n_ int, a, b, c []float64) error {
			if n++; n == fail {
				return errInjected
			}
			return cpuRef(n_, a, b, c)
		}
		err := table(&bytes.Buffer{}, cfg, ref, ozakimetal.Model{Kc: ozakimetal.KC}, stats, func() {})
		if !errors.Is(err, errInjected) {
			t.Errorf("reference call %d failing: err = %v", fail, err)
		}
	}
}

func TestRelDiffAndMedian(t *testing.T) {
	if got := relDiff([]float64{1, 2}, []float64{1, 4}); got != 0.5 {
		t.Fatalf("relDiff = %v", got)
	}
	if got := relDiff([]float64{3}, []float64{0}); got != 3 {
		t.Fatalf("relDiff vs zero = %v", got)
	}
}
