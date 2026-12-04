# ozakimetal

A Metal GPU backend for the integer GEMM of the Ozaki II scheme in
[go-blas/blas](https://github.com/go-blas/blas) (`ozaki.Backend`). Stage A:
the kernels, the exactness tests and a benchmark against Accelerate. Pure Go,
no cgo; Metal is reached through [go-macos/metal](https://github.com/go-macos/metal).

```go
be, err := ozakimetal.Open() // ErrUnsupported off darwin, ErrNoMatrixUnit without simdgroup matrices
if err != nil { ... }
defer be.Close()
err = ozaki.Gemm(m, n, k, a, lda, b, ldb, c, ldc, &ozaki.Options{Backend: be})
```

## Exactness contract

`ozaki.Backend` needs `C = A*Bt` exact in int32 for residues in [-128, 127]
and an accumulator bound `Lambda() = 2^31-1`. The GPU multiplies in float
(simdgroup 8x8 matrices) and is exact only while a float accumulator stays
below 2^24. So the K loop is cut in chunks of `KC = 1024` terms (at most
1024 * 2^14 = 2^24); after each chunk the float tile is converted to int32 and
added to an int32 accumulator. The int32 sum cannot overflow because `MatMul`
refuses a call whose `k * max|a| * max|bt|` exceeds 2^31-1 (it reads every
entry anyway when packing). `MaxK` = 131071 is the largest `k` that is always
accepted (residues at -128); `ozaki.Gemm` cuts K at 133144 for an odd modulus
(residues up to 127), and those chunks are accepted too.

Two kernels: a half-input kernel (operands packed as half, exact for
[-128, 127]) and a float-input fallback. `Open` tries half first.

## Tests

* T1 differential: model and GPU, both kernels, against `ozaki.CPU{}`.
* T2 the chunk is the proof obligation: `Model{Kc: 1024}` and the GPU kernel
  built with 1024 are exact on the worst case; the same with a chunk of 1032
  (2^24 + 1 is not a float32) fails, on the model and on the GPU.
* T3 `Open` runs a self-probe, eight repetitions of four cases: the
  Lambda-lying pattern (33x33, k = KC+1 and 4*KC) and two random problems
  (33x33 and 40x37, k above one and two chunks, with -128 and 127 over-
  represented, fresh operands each repetition) checked against plain integer
  arithmetic. It catches a wider chunk, products rounded in half precision, a
  stale or foreign tile read, and a device that is wrong only some of the time.
  A kernel that fails it is refused: `Open` returns an error that wraps both
  `ErrInexact` and `ozaki.ErrBackend`. The probe is plain Go over a `MatMul`
  function, so it is tested on models of each failure on every OS.
* T4 `ozaki.Gemm` on the backend equals `ozaki.Gemm` on the CPU (including
  k = 140000, which `ozaki` cuts into chunks above `MaxK`), and meets the
  package's error bound against a `math/big` oracle.
* The argument checks (`validate.go`) are shared by `Backend` and `Model` and
  tested on every OS; each refusal guard has a test, swept with `mutsweep`.

`Model` is the same arithmetic in pure Go with a `Kc` parameter and runs on
every OS, so Linux and Windows CI exercise T1/T2 and the validation on the
model. GPU tests skip, with the reason, when there is no device, no matrix unit
or the probe refuses the device (hosted runners); `OZAKIMETAL_REQUIRE_GPU=1`
turns the skip into a failure.

## Verified devices

* **Apple M4 Max**: the full suite passes, many times, including under `-race`.
  No other device has been verified.
* **GitHub's hosted macOS runner ("Apple Paravirtual device")**: an earlier
  head of this branch returned wrong results there, intermittently (a 33x33
  probe read tile 0 as 0 instead of 2^24, i.e. a threadgroup-memory write not
  visible to another lane; a 130x97 `ozaki.Gemm` differed from the CPU). The
  cause was not reproduced on the M4 Max. An earlier commit replaced the
  SIMD-group barriers by threadgroup barriers and let every thread reach them;
  that change is not shown to fix anything (the M4 Max passes with and without
  it), so it is not claimed as a fix. What this package guarantees instead is
  that a device whose results are inexact is refused by `Open` when the probe
  sees it (it never returns a wrong result by design, but a probe is a sample:
  a device that is wrong rarely may pass it). The macOS CI lane runs the GPU
  tests 50 times so that an intermittent failure shows.
* The kernel is written for a SIMD-group width of 32. `go-macos/metal` (v0.8.0,
  the latest release) does not expose the pipeline's `threadExecutionWidth`, so
  `Open` measures the width with a one-thread kernel that writes the MSL builtin
  `threads_per_simdgroup`, and refuses any device whose width is not 32 (or
  whose width cannot be measured) with an error wrapping `ozaki.ErrBackend`.
  The width is a software seam, so the refusal is tested off-GPU. Measured on
  the Apple M4 Max: 32.

## Benchmark

```
go run ./cmd/ozakibench            # full machine
go run ./cmd/ozakibench --single   # GOMAXPROCS=1 and VECLIB_MAXIMUM_THREADS=1
```

It times `ozaki.Gemm` (14 and 16 moduli, n = 512..8192, square, float64,
column-major) against Accelerate `cblas_dgemm` (dlopen through purego),
interleaved in rounds, median of the rounds, and prints the relative
difference between the two results. It then prints the phases of the Metal
path per `Gemm` call: pack, kernel, unpack (from `Backend.Stats`, summed over
the moduli) and "rest", the host work (scaling, residues, Garner) as the total
minus the three. It refuses to run when the 1-minute load average is above
`--max-load` (8).

Target machine: Apple M4 Max, Go 1.27.4 darwin/arm64.

### Results

**None yet.** The machine's 1-minute load was 25 to 40 when this stage was
written, so the benchmark refused to run (`1-minute load 24.8 is above 8.0`)
and the run is deferred. No speed claim is made. The phase split is therefore
also pending: the tool reports wall-clock phases from `Stats`, not a pprof
attribution.

The Accelerate binding in `cmd/ozakibench` has been built and its refusal path
run; its first measurement is the deferred run.

## License

BSD-3-Clause.
