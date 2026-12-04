package ozakimetal

import (
	"errors"
	"strings"
	"testing"

	"github.com/go-blas/blas/ozaki"
	"github.com/go-macos/metal"
)

func TestCheckWidth(t *testing.T) {
	if err := checkWidth(32); err != nil {
		t.Fatalf("width 32 refused: %v", err)
	}
	for _, w := range []int{-1, 0, 1, 8, 16, 31, 33, 64, 128} {
		err := checkWidth(w)
		if !errors.Is(err, ozaki.ErrBackend) {
			t.Errorf("width %d: err = %v, want one wrapping ozaki.ErrBackend", w, err)
		}
	}
}

// withWidth replaces the width measurement for one test.
func withWidth(t *testing.T, f func(*metal.Device) (int, error)) {
	t.Helper()
	old := widthOf
	widthOf = f
	t.Cleanup(func() { widthOf = old })
}

// requireWidth runs off-GPU: the seam never touches the device.
func TestRequireWidthThroughTheSeam(t *testing.T) {
	cases := []struct {
		name    string
		w       int
		err     error
		refused bool
	}{
		{"32", 32, nil, false},
		{"64", 64, nil, true},
		{"16", 16, nil, true},
		{"zero", 0, nil, true},
		{"unmeasurable", 0, errors.New("no pipeline"), true},
		// An error refuses even when the width it came with would pass.
		{"32 with an error", 32, errors.New("no pipeline"), true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			withWidth(t, func(*metal.Device) (int, error) { return tc.w, tc.err })
			err := requireWidth(nil)
			if !tc.refused {
				if err != nil {
					t.Fatalf("refused: %v", err)
				}
				return
			}
			if !errors.Is(err, ozaki.ErrBackend) {
				t.Fatalf("err = %v, want one wrapping ozaki.ErrBackend", err)
			}
			if tc.err != nil && !errors.Is(err, ozaki.ErrBackend) {
				t.Fatalf("an unmeasurable width was not refused as ErrBackend: %v", err)
			}
		})
	}
}

// Each device call of the measurement that fails is reported, naming the step,
// and the measurement then gives no width.
func TestDeviceWidthReportsEveryFailedStep(t *testing.T) {
	be := gpuOrSkip(t)
	defer be.Close()
	boom := errors.New("boom")
	steps := []struct {
		name string
		set  func()
		want string
	}{
		{"compile", func() {
			widthSteps.compile = func(*metal.Device, string) (*metal.Library, error) { return nil, boom }
		}, "compiling the width kernel"},
		{"pipeline", func() {
			widthSteps.pipeline = func(*metal.Library, string) (*metal.Pipeline, error) { return nil, boom }
		}, "building the width pipeline"},
		{"buffer", func() {
			widthSteps.newBuffer = func(*metal.Device, int) (*metal.Buffer, error) { return nil, boom }
		}, "allocating the width buffer"},
		{"run", func() {
			widthSteps.run = func(*metal.Device, func(*metal.Encoder)) error { return boom }
		}, "running the width kernel"},
	}
	for _, st := range steps {
		t.Run(st.name, func(t *testing.T) {
			old := widthSteps
			t.Cleanup(func() { widthSteps = old })
			st.set()
			w, err := deviceWidth(be.dev)
			if !errors.Is(err, boom) || !strings.Contains(err.Error(), st.want) {
				t.Fatalf("err = %v, want %q wrapping the step's error", err, st.want)
			}
			if w != 0 {
				t.Fatalf("width %d with an error", w)
			}
		})
	}
}

// On a GPU: the measured width is 32 on the verified device, and an Open on a
// device that reports another width is refused with ozaki.ErrBackend.
func TestDeviceWidthAndOpenRefusal(t *testing.T) {
	be := gpuOrSkip(t)
	defer be.Close()
	w, err := deviceWidth(be.dev)
	if err != nil {
		t.Fatalf("deviceWidth: %v", err)
	}
	t.Logf("GPU %s: SIMD-group width %d", be.Device(), w)
	if w != simdWidth {
		t.Fatalf("width %d on a device Open accepted", w)
	}
	withWidth(t, func(*metal.Device) (int, error) { return 64, nil })
	b2, err := Open()
	if err == nil {
		b2.Close()
		t.Fatal("Open accepted a device reporting a SIMD-group width of 64")
	}
	if !errors.Is(err, ozaki.ErrBackend) {
		t.Fatalf("err = %v, want one wrapping ozaki.ErrBackend", err)
	}
}
