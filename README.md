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
added to an int32 accumulator. `K` is limited to `MaxK` = 131071, so the int32
sum cannot overflow.

Two kernels: a half-input kernel (operands packed as half, exact for
[-128, 127]) and a float-input fallback. `Open` tries half first.

## Tests

* T1 differential: model and GPU, both kernels, against `ozaki.CPU{}`.
* T2 the chunk is the proof obligation: `Model{Kc: 1024}` and the GPU kernel
  built with 1024 are exact on the worst case; the same with a chunk of 1032
  (2^24 + 1 is not a float32) fails, on the model and on the GPU.
* T3 `Open` runs a self-probe (33x33, k = KC+1 and 4*KC, a pattern that tells
  the 1024-chunk arithmetic from a wider one) and refuses a kernel that lies
  with `ErrInexact`.
* T4 `ozaki.Gemm` on the backend equals `ozaki.Gemm` on the CPU, and meets the
  package's error bound against a `math/big` oracle.
* Every refusal guard has a test; the suite was swept with `mutsweep`.

`Model` is the same arithmetic in pure Go with a `Kc` parameter and runs on
every OS, so Linux and Windows CI exercise T1/T2 on the model. GPU tests skip,
with the reason, when there is no device or no matrix unit (hosted runners);
`OZAKIMETAL_REQUIRE_GPU=1` turns the skip into a failure.

`Open` does not wrap `ozaki.ErrBackend`: this package imports go-blas/blas in
tests only. `ozaki.Gemm` wraps `MatMul` errors in `ErrBackend` itself.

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
