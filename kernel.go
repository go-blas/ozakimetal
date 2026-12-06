package ozakimetal

import (
	"strconv"
	"strings"
)

// KC is the in-kernel chunk of the inner dimension: every KC terms each float
// tile element is converted to an int and added into an int32 tile, and the
// float accumulator restarts from zero. 2^24 / 2^14 = 1024: every product of
// two residues in [-128, 127] is at most 2^14 in magnitude, so a float
// accumulator that has absorbed at most 1024 products holds, in ANY summation
// order, a sum of a subset of them and so an integer of magnitude at most
// 2^24, which float32 represents exactly. 1024 is a multiple of the
// simdgroup step 8 (128 steps).
const KC = 1024

// kernelSource is the Metal Shading Language kernel, with two macros: TYPE is
// the operand element type (half or float) and KCHUNK the chunk above.
//
// One SIMD-group computes a 32 x 32 block of C as 4 x 4 tiles of 8 x 8
// (simdgroup_matrix, MSL spec 6.8). Operands are row-major with row length Kp
// (a multiple of 8): A is Mp x Kp and Bt is Np x Kp, so both are read along
// contiguous rows, and the B tile is loaded transposed (simdgroup_load's
// transpose_matrix). Float tiles are converted to int through threadgroup
// memory with simdgroup_store, which the spec lists (Table 6.9), so nothing
// depends on the lane layout of a SIMD-group matrix.
const kernelSource = `
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
struct P { uint Kp; uint Np; uint blocksN; uint blocks; uint M; uint N; uint kcO; uint mod; uint plane; };
kernel void mm(device const TYPE *A [[buffer(0)]], device const TYPE *Bt [[buffer(1)]],
               device int *C [[buffer(2)]], constant P &p [[buffer(3)]],
               device uint *geo [[buffer(4)]],
               uint tid [[thread_position_in_grid]],
               uint lane [[thread_index_in_simdgroup]],
               uint sgi [[simdgroup_index_in_threadgroup]],
               uint simd [[threads_per_simdgroup]],
               uint group [[threads_per_threadgroup]]) {
    // The geometry this pipeline runs with, read back by Open (width.go).
    if (tid == 0) { geo[0] = simd; geo[1] = group; }
    threadgroup float scr[32][64];
    // Every thread of the threadgroup reaches every barrier below, so the
    // SIMD-groups past the last block run on block 0 and do not store.
    uint sg = tid / 32;
    bool live = sg < p.blocks;
    if (!live) sg = 0;
    uint bi = sg / p.blocksN, bj = sg % p.blocksN;
    int iacc[16][2];
    for (uint t = 0; t < 16; t++) { iacc[t][0] = 0; iacc[t][1] = 0; }
    for (uint k0 = 0; k0 < p.Kp; k0 += KCHUNK) {
        uint k1 = min(k0 + (uint)KCHUNK, p.Kp);
        simdgroup_matrix<float,8,8> acc[16];
        for (uint t = 0; t < 16; t++) acc[t] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        for (uint k = k0; k < k1; k += 8) {
            simdgroup_matrix<TYPE,8,8> a[4], b[4];
            for (uint r = 0; r < 4; r++) simdgroup_load(a[r], A, p.Kp, ulong2(k, bi * 32 + r * 8));
            for (uint c = 0; c < 4; c++) simdgroup_load(b[c], Bt, p.Kp, ulong2(k, bj * 32 + c * 8), true);
            for (uint r = 0; r < 4; r++)
                for (uint c = 0; c < 4; c++)
                    simdgroup_multiply_accumulate(acc[r * 4 + c], a[r], b[c], acc[r * 4 + c]);
        }
        for (uint t = 0; t < 16; t++) {
            simdgroup_store(acc[t], scr[sgi], 8);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            iacc[t][0] += int(scr[sgi][lane * 2]);
            iacc[t][1] += int(scr[sgi][lane * 2 + 1]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (!live) return;
    for (uint t = 0; t < 16; t++) {
        for (uint e = 0; e < 2; e++) {
            uint idx = lane * 2 + e;
            uint row = bi * 32 + (t / 4) * 8 + idx / 8;
            uint col = bj * 32 + (t % 4) * 8 + idx % 8;
            C[row * p.Np + col] = iacc[t][e];
        }
    }
}`

// source returns the kernel for an operand type and a chunk length.
func source(typ string, kc int) string {
	return strings.NewReplacer("TYPE", typ, "KCHUNK", strconv.Itoa(kc)).Replace(kernelSource)
}
