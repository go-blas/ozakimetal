//go:build darwin

package main

import "testing"

func TestAccelerateMultiplies(t *testing.T) {
	ref, err := openAccelerate()
	if err != nil {
		t.Fatal(err)
	}
	// Column-major 2x2: A = [[1,3],[2,4]], B = [[5,7],[6,8]].
	a, b, c := []float64{1, 2, 3, 4}, []float64{5, 6, 7, 8}, make([]float64, 4)
	if err := ref(2, a, b, c); err != nil {
		t.Fatal(err)
	}
	for i, want := range []float64{23, 34, 31, 46} {
		if c[i] != want {
			t.Fatalf("c = %v", c)
		}
	}
}

func TestAccelerateRefusesBadArguments(t *testing.T) {
	ref, err := openAccelerate()
	if err != nil {
		t.Fatal(err)
	}
	ok := make([]float64, 4)
	for name, call := range map[string]func() error{
		"n=0":     func() error { return ref(0, ok, ok, ok) },
		"n huge":  func() error { return ref(1<<31, ok, ok, ok) },
		"short a": func() error { return ref(2, ok[:3], ok, ok) },
		"short b": func() error { return ref(2, ok, ok[:3], ok) },
		"short c": func() error { return ref(2, ok, ok, ok[:3]) },
	} {
		if call() == nil {
			t.Errorf("%s accepted", name)
		}
	}
}

func TestOpenAccelerateReportsAMissingLibrary(t *testing.T) {
	old := accelerateLib
	defer func() { accelerateLib = old }()
	accelerateLib = "/no/such/library.dylib"
	if _, err := openAccelerate(); err == nil {
		t.Fatal("a missing library opened")
	}
}

func TestLoadAverage(t *testing.T) {
	l, err := getLoadAvg()
	if err != nil || l < 0 {
		t.Fatalf("getLoadAvg = %v, %v", l, err)
	}
	old, oldN := libSystem, loadSamples
	defer func() { libSystem, loadSamples = old, oldN }()
	loadSamples = 0
	if _, err := getLoadAvg(); err == nil {
		t.Fatal("zero samples accepted")
	}
	loadSamples = oldN
	libSystem = "/no/such/library.dylib"
	if _, err := getLoadAvg(); err == nil {
		t.Fatal("a missing libSystem opened")
	}
}
