package main

import (
	"bytes"
	"errors"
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

func TestRunWithoutAccelerate(t *testing.T) {
	oldRef, oldLoad := openRef, loadAvg
	defer func() { openRef, loadAvg = oldRef, oldLoad }()
	openRef, loadAvg = nil, nil
	if err := run(&bytes.Buffer{}, config{}); !errors.Is(err, errNoRef) {
		t.Fatalf("err = %v", err)
	}
}

func TestRootCmdRefusesBadFlags(t *testing.T) {
	for _, args := range [][]string{{"--sizes", "x"}, {"--moduli", "0"}, {"--rounds", "0"}, {"extra"}} {
		cmd := RootCmd()
		cmd.SetArgs(args)
		cmd.SetOut(&bytes.Buffer{})
		cmd.SetErr(&bytes.Buffer{})
		if err := cmd.Execute(); err == nil {
			t.Errorf("%v accepted", args)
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
