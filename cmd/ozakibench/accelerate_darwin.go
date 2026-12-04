//go:build darwin

package main

import (
	"errors"
	"fmt"

	"github.com/ebitengine/purego"
)

const (
	cblasColMajor = 102
	cblasNoTrans  = 111
)

// Seams for the tests.
var (
	accelerateLib       = "/System/Library/Frameworks/Accelerate.framework/Accelerate"
	libSystem           = "/usr/lib/libSystem.B.dylib"
	loadSamples   int32 = 3
)

func init() {
	openRef = openAccelerate
	loadAvg = getLoadAvg
}

func openAccelerate() (gemmer, error) {
	h, err := purego.Dlopen(accelerateLib, purego.RTLD_NOW|purego.RTLD_GLOBAL)
	if err != nil {
		return nil, fmt.Errorf("ozakibench: Accelerate: %w", err)
	}
	var dgemm func(order, ta, tb, m, n, k int32, alpha float64, a *float64, lda int32, b *float64, ldb int32, beta float64, c *float64, ldc int32)
	purego.RegisterLibFunc(&dgemm, h, "cblas_dgemm")
	return func(n int, a, b, c []float64) error {
		if n < 1 || n > 1<<30 || len(a) < n*n || len(b) < n*n || len(c) < n*n {
			return errors.New("ozakibench: bad dgemm arguments")
		}
		dgemm(cblasColMajor, cblasNoTrans, cblasNoTrans, int32(n), int32(n), int32(n), 1, &a[0], int32(n), &b[0], int32(n), 0, &c[0], int32(n))
		return nil
	}, nil
}

func getLoadAvg() (float64, error) {
	h, err := purego.Dlopen(libSystem, purego.RTLD_NOW|purego.RTLD_GLOBAL)
	if err != nil {
		return 0, err
	}
	var getloadavg func(*float64, int32) int32
	purego.RegisterLibFunc(&getloadavg, h, "getloadavg")
	var l [3]float64
	if getloadavg(&l[0], loadSamples) < 1 {
		return 0, errors.New("ozakibench: getloadavg failed")
	}
	return l[0], nil
}
