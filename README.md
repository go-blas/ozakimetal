# ozakimetal

A Metal GPU backend for the integer GEMM of the Ozaki II scheme in
[go-blas/blas](https://github.com/go-blas/blas) (`ozaki.Backend` and
`ozaki.BatchBackend`): the kernels, the exactness tests and a benchmark against
Accelerate. Pure Go,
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

## Batch path (`OpenBatch`)

`OpenBatch()` returns a `*Batch`, which embeds `*Backend` (plain `MatMul`
works unchanged) and implements `ozaki.BatchBackend`. `Residues(m, n, k, a, bt,
ms, res)` does in one GPU submission what `ozaki.Gemm` otherwise does with one
`MatMul` round trip per modulus and chunk, from the scaled operands uploaded
once:

- the residue reduction of A' and B'ᵀ modulo every modulus. The GPU has no
  float64, so the operands go up as their binary64 bits and are decoded on the
  device (`M * 2^e`, with a table of `2^e mod m` computed by the host);
- the chunked exact integer GEMM, with the int32 tile reduced modulo m every
  run of the inner dimension whose int32 sum cannot overflow;
- the final mod, written as one `uint16` residue per element.

The output equals `ozaki.CPUBatch` exactly, and `ozaki.Gemm` with a `*Batch`
gives the same bits as with the plain `*Backend`. Arguments are checked in plain
Go before any device allocation: a wrong argument wraps `ozaki.ErrArg`, a
problem whose operands, residue planes or grids do not fit one GPU buffer wraps
`ozaki.ErrSize`, and every size is computed with overflow checks (refuse, never
wrap); the grids are checked against a bound of their own (2^31-1 threads, a
test lowers it to drive the refusal). `Residues` is safe for concurrent use:
calls on one `Batch` are serialised (a concurrent test under `-race`; the detector cannot see writes into GPU memory, so a missing lock would show as wrong residues or a race on the buffers' fields). Moduli are 2..256, at most 1024 of them. `OpenBatch` also probes
`Residues` (the lying pattern, a plane longer than one int32 chunk, operands
beyond 2^53) against an independent exact reference and refuses a device that
gets one wrong (`ErrInexact`, wrapping `ozaki.ErrBackend`).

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
* The kernel is written for a SIMD-group width of 32 and a threadgroup of at
  most 32 SIMD-groups (its scratch is one row per SIMD-group). `go-macos/metal`
  (v0.8.0, the latest release) does not expose the pipeline's
  `threadExecutionWidth` or `maxTotalThreadsPerThreadgroup`, so `Open` runs the
  kernel's own pipeline once on an empty problem over 2048 threads, and the
  kernel's thread 0 writes the MSL builtins `threads_per_simdgroup` and
  `threads_per_threadgroup` to a buffer. `Open` refuses the pipeline, with a
  `*GeometryError` that wraps `ozaki.ErrBackend`, unless the width is 32 and
  the threadgroup is a positive multiple of 32 of at most 1024 threads (or if
  the measurement fails). That is all it checks: the numbers of one probe
  dispatch of each kernel, not what a later dispatch of another size gets (the
  grid of `MatMul` is `min(maximum, blocks*32)` threads per group, a multiple
  of 32 when the maximum is). The checks on the numbers are tested off-GPU;
  the measurement itself is exercised on the GPU only. Measured on the Apple
  M4 Max: width 32, threadgroup 1024.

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

Apple M4 Max (16 cores), Go 1.27.4 darwin/arm64, Accelerate `cblas_dgemm`
as the reference, 5 interleaved rounds per size, median. Raw output:
`bench/v0.7.0-full.txt`.

**go-blas/blas v0.7.0 (ozakimetal v0.1.1 as released), full machine,
1-minute load 7.1 when the run started** (the tool checks the load once, at
the start; it was not sampled during the run):

|    n | moduli | ozaki ms | Accelerate ms | ratio |
|-----:|-------:|---------:|--------------:|------:|
|  512 |     14 |   264.76 |          0.44 |   607 |
|  512 |     16 |   341.23 |          0.43 |   795 |
| 1024 |     14 |  1028.55 |          2.83 |   364 |
| 1024 |     16 |  1343.12 |          2.91 |   461 |
| 2048 |     14 |  4349.62 |         24.17 |   180 |
| 2048 |     16 |  5533.44 |         21.46 |   258 |
| 4096 |     14 | 16849.19 |        187.96 |    90 |
| 4096 |     16 | 22290.27 |        185.80 |   120 |

Phases at n = 4096, mean ms per `Gemm`:

| moduli | total | pack | kernel | unpack | rest (host: scaling, residues, Garner) |
|-------:|------:|-----:|-------:|-------:|-----:|
| 14 | 16784.86 | 48.92 | 368.18 | 8.83 | 16358.93 |
| 16 | 22259.75 | 59.93 | 407.96 | 9.49 | 21782.38 |

The phase figures are means over the rounds (the comparison tables are
medians). The unsplit host "rest" phase (scaling + residues + Garner, not
separated by the tool) is 97.5 to 97.9 % of the time; the Metal kernel is
about 2 %. n = 8192 was not run in this session. (The run durations quoted here before
(203 s and about 320 s) had no file under `bench/` and are dropped.) Against the design's success criterion (below Accelerate full
machine at n >= 4096) the v0.7.0 result is a failure by 90 to 120 times.
The tool splits the host work as one "rest" figure; the five-way split
(scaling, residues, accumulate, Garner) needs a finer instrument.

**go-blas/blas v0.8.0 (stage B, fixed-width Garner), full machine, load 7.1
at the start** (`bench/v0.8.0-full.txt`; the v0.7.0 run was taken hours
earlier, under another load, so the comparison is indicative; the max relative
difference to Accelerate is identical in both):

|    n | moduli | ozaki ms | Accelerate ms | ratio | v0.7.0 ozaki ms |
|-----:|-------:|---------:|--------------:|------:|----------------:|
|  512 |     14 |   163.35 |          0.44 |   369 |          264.76 |
|  512 |     16 |   213.30 |          0.45 |   476 |          341.23 |
| 1024 |     14 |   615.99 |          2.82 |   218 |         1028.55 |
| 1024 |     16 |   820.43 |          3.07 |   267 |         1343.12 |
| 2048 |     14 |  2553.43 |         22.18 |   115 |         4349.62 |
| 2048 |     16 |  3427.98 |         26.70 |   128 |         5533.44 |
| 4096 |     14 |  9946.65 |        214.82 |    46 |        16849.19 |
| 4096 |     16 | 13588.56 |        211.33 |    64 |        22290.27 |

Phases at n = 4096 (v0.8.0), mean ms per `Gemm`:

| moduli | total | pack | kernel | unpack | rest |
|-------:|------:|-----:|-------:|-------:|-----:|
| 14 | 9962.19 | 59.16 | 314.36 | 11.75 | 9576.92 |
| 16 | 14636.35 | 78.27 | 414.66 | 14.64 | 14128.78 |

Stage B cuts the time by about 40 % but the unsplit host "rest" phase is still
96 to 97 % of it (means, as above), and the success criterion (below Accelerate full machine at
n >= 4096) is still missed, by 46 to 64 times. Single core
(`bench/v0.8.0-single.txt`, load 7.8, n up to 2048 only; n = 4096 not run for
time) gives the same ozaki times as the full machine (n = 2048: 2587 and
3333 ms against 2553 and 3428 ms) while Accelerate is 1.6 to 2.0 times slower
than on the full machine. This suggests, but does not prove, that the "rest"
phase is not parallelised: it is inferred from the single-core and
full-machine times being alike, not from a profile. The T4 equality
tests pass with v0.8.0 (`bench/v0.8.0-test.txt`, `TestT4GemmEqualsCPU` model
and both GPU kernels). The v0.7.0 `--single` run was not taken.

The tables above are against go-blas/blas v0.7.0 and v0.8.0. A rerun against
go-blas/blas v0.9.0 is pending; no number in this section is from it.

## License

BSD-3-Clause.
