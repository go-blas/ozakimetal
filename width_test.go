package ozakimetal

import (
	"errors"
	"strings"
	"testing"

	"github.com/go-blas/blas/ozaki"
	"github.com/go-macos/metal"
)

func TestCheckGeometry(t *testing.T) {
	cases := []struct {
		name    string
		g       geometry
		refused bool
	}{
		{"32 and 1024", geometry{32, 1024}, false},
		{"32 and 32", geometry{32, 32}, false},
		{"32 and 896", geometry{32, 896}, false},
		{"width 64", geometry{64, 1024}, true},
		{"width 16", geometry{16, 1024}, true},
		{"width 0", geometry{0, 1024}, true},
		{"group 0", geometry{32, 0}, true},
		{"group negative", geometry{32, -32}, true},
		{"group not a multiple of 32", geometry{32, 1000}, true},
		{"group 48", geometry{32, 48}, true},
		{"group above 1024", geometry{32, 1056}, true},
		{"group is the whole probe", geometry{32, probeThreads}, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := checkGeometry(tc.g)
			if !tc.refused {
				if err != nil {
					t.Fatalf("refused: %v", err)
				}
				return
			}
			if !errors.Is(err, ozaki.ErrBackend) {
				t.Fatalf("err = %v, want one wrapping ozaki.ErrBackend", err)
			}
			var ge *GeometryError
			if !errors.As(err, &ge) {
				t.Fatalf("err = %v, want a *GeometryError", err)
			}
			if ge.SIMDWidth != tc.g.simd || ge.GroupSize != tc.g.group {
				t.Fatalf("GeometryError = %+v, want the measured %+v", *ge, tc.g)
			}
		})
	}
}

// withGeometry replaces the geometry measurement for one test.
func withGeometry(t *testing.T, f func(*metal.Device, *metal.Pipeline, *metal.Buffer) (geometry, error)) {
	t.Helper()
	old := geometryOf
	geometryOf = f
	t.Cleanup(func() { geometryOf = old })
}

// requireGeometry runs off-GPU: the seam never touches the device.
func TestRequireGeometryThroughTheSeam(t *testing.T) {
	boom := errors.New("no pipeline")
	cases := []struct {
		name    string
		g       geometry
		err     error
		refused bool
	}{
		{"32 and 1024", geometry{32, 1024}, nil, false},
		{"width 64", geometry{64, 1024}, nil, true},
		{"zero", geometry{}, nil, true},
		{"group of 48", geometry{32, 48}, nil, true},
		// An error refuses even when the numbers it came with would pass.
		{"valid numbers with an error", geometry{32, 1024}, boom, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			withGeometry(t, func(*metal.Device, *metal.Pipeline, *metal.Buffer) (geometry, error) { return tc.g, tc.err })
			err := requireGeometry(nil, nil, nil)
			if !tc.refused {
				if err != nil {
					t.Fatalf("refused: %v", err)
				}
				return
			}
			if !errors.Is(err, ozaki.ErrBackend) {
				t.Fatalf("err = %v, want one wrapping ozaki.ErrBackend", err)
			}
			if tc.err != nil && !errors.Is(err, tc.err) {
				t.Fatalf("err = %v, lost the cause of the failed measurement (want errors.Is %v)", err, tc.err)
			}
		})
	}
}

// The failed device call of the measurement is reported, naming the step, and
// wraps its cause.
func TestMeasureGeometryReportsAFailedRun(t *testing.T) {
	be := gpuOrSkip(t)
	defer be.Close()
	boom := errors.New("boom")
	old := geometrySteps
	t.Cleanup(func() { geometrySteps = old })
	geometrySteps.run = func(*metal.Device, func(*metal.Encoder)) error { return boom }
	g, err := measureGeometry(be.dev, be.pipe, be.geo)
	if !errors.Is(err, boom) || !strings.Contains(err.Error(), "running the geometry probe") {
		t.Fatalf("err = %v, want the probe step wrapping the cause", err)
	}
	if g != (geometry{}) {
		t.Fatalf("geometry %+v with an error", g)
	}
}

// The buffer allocation of Open reports its cause and refuses as ErrBackend.
func TestOpenReportsAFailedGeometryBuffer(t *testing.T) {
	be := gpuOrSkip(t)
	be.Close()
	boom := errors.New("boom")
	old := geometrySteps
	t.Cleanup(func() { geometrySteps = old })
	geometrySteps.newBuffer = func(*metal.Device, int) (*metal.Buffer, error) { return nil, boom }
	b, err := Open()
	if err == nil {
		b.Close()
		t.Fatal("Open succeeded without a geometry buffer")
	}
	if !errors.Is(err, boom) || !errors.Is(err, ozaki.ErrBackend) {
		t.Fatalf("err = %v, want one wrapping the cause and ozaki.ErrBackend", err)
	}
}

// On a GPU: the geometry of the pipeline the backend runs is accepted, is read
// from that pipeline, and an Open on a pipeline that reports another geometry
// is refused with a *GeometryError.
func TestGeometryOfTheRunningPipelineAndOpenRefusal(t *testing.T) {
	be := gpuOrSkip(t)
	defer be.Close()
	g, err := measureGeometry(be.dev, be.pipe, be.geo)
	if err != nil {
		t.Fatalf("measureGeometry: %v", err)
	}
	t.Logf("GPU %s: SIMD-group width %d, threadgroup %d", be.Device(), g.simd, g.group)
	if err := checkGeometry(g); err != nil {
		t.Fatalf("a geometry Open accepted is refused: %v", err)
	}
	for _, bad := range []geometry{{64, 1024}, {32, 1000}} {
		withGeometry(t, func(*metal.Device, *metal.Pipeline, *metal.Buffer) (geometry, error) { return bad, nil })
		b2, err := Open()
		if err == nil {
			b2.Close()
			t.Fatalf("Open accepted a pipeline reporting %+v", bad)
		}
		var ge *GeometryError
		if !errors.Is(err, ozaki.ErrBackend) || !errors.As(err, &ge) || ge.SIMDWidth != bad.simd || ge.GroupSize != bad.group {
			t.Fatalf("err = %v, want a *GeometryError for %+v wrapping ozaki.ErrBackend", err, bad)
		}
	}
}
