// Command ozakibench times ozaki.Gemm on the Metal backend against Accelerate's
// cblas_dgemm, interleaving the two in rounds, and splits the time of the
// Metal path into phases.
//
//	go run ./cmd/ozakibench                       # full machine
//	go run ./cmd/ozakibench --single              # one core on both sides
//
// It refuses to measure when the 1-minute load average is above --max-load
// (default 8): a time taken under load measures the load.
package main

import (
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/go-blas/blas/ozaki"
	"github.com/go-blas/ozakimetal"
	"github.com/go-hamadryad/hamadryad/cobra"
)

// maxWorkBytes is 64 GiB, capped at the platform's int so that a 32-bit build
// (which ozaki refuses above its int) still runs the table.
var maxWorkBytes = min(int64(1)<<36, int64(math.MaxInt))

var (
	osExit      = os.Exit
	setenv      = os.Setenv
	openBackend = ozakimetal.Open
)

// Platform seams, filled by accelerate_darwin.go.
var (
	// openRef returns Accelerate's dgemm: c := a*b, column-major n x n.
	openRef func() (gemmer, error)
	// loadAvg returns the 1-minute load average.
	loadAvg func() (float64, error)
)

type gemmer func(n int, a, b, c []float64) error

// errNoRef reports a platform without Accelerate.
var errNoRef = errors.New("ozakibench: Accelerate is only available on darwin")

type config struct {
	sizes   []int
	moduli  []int
	rounds  int
	single  bool
	maxLoad float64
}

func main() {
	if err := RootCmd().Execute(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		osExit(1)
	}
}

// RootCmd builds the command.
func RootCmd() *cobra.Command {
	var sizes, moduli string
	cfg := config{}
	cmd := &cobra.Command{
		Use:           "ozakibench",
		Short:         "Time ozaki.Gemm on Metal against Accelerate cblas_dgemm",
		SilenceUsage:  true,
		SilenceErrors: true,
		Args:          cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			var err error
			if cfg.sizes, err = ints(sizes); err != nil {
				return err
			}
			if cfg.moduli, err = ints(moduli); err != nil {
				return err
			}
			if cfg.rounds < 1 {
				return errors.New("ozakibench: --rounds must be at least 1")
			}
			return run(cmd.OutOrStdout(), cfg)
		},
	}
	f := cmd.Flags()
	f.StringVar(&sizes, "sizes", "512,1024,2048,4096,8192", "matrix sizes n (square)")
	f.StringVar(&moduli, "moduli", "14,16", "numbers of moduli")
	f.IntVar(&cfg.rounds, "rounds", 5, "interleaved rounds per size")
	f.BoolVar(&cfg.single, "single", false, "one core: GOMAXPROCS=1 and VECLIB_MAXIMUM_THREADS=1")
	f.Float64Var(&cfg.maxLoad, "max-load", 8, "refuse to measure above this 1-minute load average")
	return cmd
}

func ints(s string) ([]int, error) {
	var out []int
	for _, f := range strings.Split(s, ",") {
		v, err := strconv.Atoi(strings.TrimSpace(f))
		if err != nil || v < 1 {
			return nil, fmt.Errorf("ozakibench: %q is not a positive integer", f)
		}
		out = append(out, v)
	}
	return out, nil
}

func run(w io.Writer, cfg config) error {
	if openRef == nil || loadAvg == nil {
		return errNoRef
	}
	if cfg.single {
		// Accelerate reads the variable when it first loads.
		if err := setenv("VECLIB_MAXIMUM_THREADS", "1"); err != nil {
			return err
		}
		runtime.GOMAXPROCS(1)
	}
	load, err := loadAvg()
	if err != nil {
		return err
	}
	if load > cfg.maxLoad {
		return fmt.Errorf("ozakibench: 1-minute load %.1f is above %.1f: not measuring, defer the run", load, cfg.maxLoad)
	}
	ref, err := openRef()
	if err != nil {
		return err
	}
	be, err := openBackend()
	if err != nil {
		return err
	}
	defer be.Close()
	mode := "full machine"
	if cfg.single {
		mode = "single core"
	}
	fmt.Fprintf(w, "# %s, GOMAXPROCS=%d, backend %s, load %.1f, %d rounds, median of rounds\n", mode, runtime.GOMAXPROCS(0), be.Name(), load, cfg.rounds)
	return table(w, cfg, ref, be, be.Stats, be.ResetStats)
}

type phase struct{ total, pack, kernel, unpack time.Duration }

// table writes the comparison and the phase split. The backend is a
// Backend whose Stats are read around the timed calls.
func table(w io.Writer, cfg config, ref gemmer, be ozaki.Backend, stats func() ozakimetal.Stats, reset func()) error {
	fmt.Fprintf(w, "%6s %6s %12s %12s %8s %10s\n", "n", "moduli", "ozaki ms", "accel ms", "ratio", "max rel")
	var phases []string
	for _, n := range cfg.sizes {
		a, b := fill(n*n, 1), fill(n*n, 2)
		co, cr := make([]float64, n*n), make([]float64, n*n)
		if err := ref(n, a, b, cr); err != nil { // warm-up, and the reference result
			return err
		}
		for _, s := range cfg.moduli {
			opt := &ozaki.Options{Moduli: s, Backend: be, MaxWorkBytes: maxWorkBytes}
			if err := ozaki.Gemm(n, n, n, a, n, b, n, co, n, opt); err != nil {
				return fmt.Errorf("n=%d moduli=%d: %w", n, s, err)
			}
			var ot, at []time.Duration
			var ph phase
			for r := 0; r < cfg.rounds; r++ { // interleaved: ours, then Accelerate
				reset()
				start := time.Now()
				if err := ozaki.Gemm(n, n, n, a, n, b, n, co, n, opt); err != nil {
					return err
				}
				d := time.Since(start)
				st := stats()
				ot = append(ot, d)
				ph.total += d
				ph.pack += st.Pack
				ph.kernel += st.Kernel
				ph.unpack += st.Unpack
				start = time.Now()
				if err := ref(n, a, b, cr); err != nil {
					return err
				}
				at = append(at, time.Since(start))
			}
			mo, ma := median(ot), median(at)
			fmt.Fprintf(w, "%6d %6d %12.2f %12.2f %8.2f %10.2e\n", n, s, ms(mo), ms(ma), float64(mo)/float64(ma), relDiff(co, cr))
			r := time.Duration(cfg.rounds)
			rest := ph.total - ph.pack - ph.kernel - ph.unpack
			phases = append(phases, fmt.Sprintf("%6d %6d %10.2f %10.2f %10.2f %10.2f %10.2f", n, s,
				ms(ph.total/r), ms(ph.pack/r), ms(ph.kernel/r), ms(ph.unpack/r), ms(rest/r)))
		}
	}
	fmt.Fprintf(w, "\nphases of the Metal path, mean ms per Gemm (pack, kernel and unpack are summed over the moduli;\nrest = residues, Garner and scaling on the host, i.e. total minus the three)\n")
	fmt.Fprintf(w, "%6s %6s %10s %10s %10s %10s %10s\n", "n", "moduli", "total", "pack", "kernel", "unpack", "rest")
	for _, p := range phases {
		fmt.Fprintln(w, p)
	}
	return nil
}

func fill(n int, seed uint64) []float64 {
	v := make([]float64, n)
	x := seed*0x9E3779B97F4A7C15 + 1
	for i := range v {
		x ^= x << 13
		x ^= x >> 7
		x ^= x << 17
		v[i] = float64(int64(x>>11))/float64(1<<52) - 1
	}
	return v
}

func relDiff(c, ref []float64) float64 {
	var num, den float64
	for i := range c {
		d := c[i] - ref[i]
		if d < 0 {
			d = -d
		}
		r := ref[i]
		if r < 0 {
			r = -r
		}
		num = max(num, d)
		den = max(den, r)
	}
	if den == 0 {
		return num
	}
	return num / den
}

func median(d []time.Duration) time.Duration {
	s := slices.Clone(d)
	slices.Sort(s)
	return s[len(s)/2]
}

func ms(d time.Duration) float64 { return float64(d) / float64(time.Millisecond) }
