package ozakimetal

import (
	"strconv"
	"strings"
)

// batchKernelSource holds the two kernels of the batch path, with the macros
// TYPE (half or float, as in kernelSource) and KCHUNK (KC).
//
// red reduces one scaled operand modulo one modulus. The operand is the raw
// IEEE-754 binary64 bits of the integer-valued float64 matrix (an Apple GPU has
// no float64; the bits are read as ulong and decoded here): x = M * 2^e with M
// the 53-bit significand, e = exponent - 1075. For e < 0 the value is an
// integer, so M is shifted right exactly; for e >= 0 the residue is
// (M mod m) * (2^e mod m) mod m with 2^e mod m read from a table the host
// computed for the largest e of the data. The result is the symmetric residue
// of ozaki.residue, in [-m/2, m/2), written as TYPE into a zero-padded
// rows-padded x Kp matrix, which is the layout of the mm kernel's operands.
//
// mmb is the mm kernel followed, every kcO terms of the inner dimension (the
// longest run whose int32 sum cannot overflow, a multiple of KC), by the
// reduction of the int32 tile modulo m into a running residue, and ending in
// one uint16 residue per element of the (unpadded) result plane. So the chunked
// exact integer GEMM and the final mod stay on the GPU.
const batchKernelSource = `
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
struct RP { uint rows; uint k; uint kp; uint total; uint mod; uint tabOff; uint top; };
kernel void red(device const ulong *X [[buffer(0)]], device TYPE *R [[buffer(1)]],
                device const uint *tab [[buffer(2)]], constant RP &p [[buffer(3)]],
                uint tid [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    uint row = tid / p.kp, col = tid % p.kp;
    int out = 0;
    if (row < p.rows && col < p.k) {
        ulong bits = X[(ulong)row * p.k + col];
        uint ex = (uint)((bits >> 52) & 0x7ffUL);
        if (ex != 0) {
            ulong M = (bits & 0xfffffffffffffUL) | 0x10000000000000UL;
            int e = (int)ex - 1075;
            ulong m = (ulong)p.mod;
            ulong r;
            if (e < 0) {
                r = (-e >= 64) ? 0UL : ((M >> (uint)(-e)) % m);
            } else {
                r = ((M % m) * (ulong)tab[p.tabOff + min((uint)e, p.top)]) % m;
            }
            if ((bits >> 63) != 0 && r != 0) r = m - r;
            out = (int)r;
            if (out > (int)((m - 1) / 2)) out -= (int)m;
        }
    }
    R[tid] = (TYPE)out;
}
kernel void mmb(device const TYPE *A [[buffer(0)]], device const TYPE *Bt [[buffer(1)]],
                device ushort *C [[buffer(2)]], constant P &p [[buffer(3)]],
                device uint *geo [[buffer(4)]],
                uint tid [[thread_position_in_grid]],
                uint lane [[thread_index_in_simdgroup]],
                uint sgi [[simdgroup_index_in_threadgroup]],
                uint simd [[threads_per_simdgroup]],
                uint group [[threads_per_threadgroup]]) {
    if (tid == 0) { geo[0] = simd; geo[1] = group; }
    threadgroup float scr[32][64];
    uint sg = tid / 32;
    bool live = sg < p.blocks;
    if (!live) sg = 0;
    uint bi = sg / p.blocksN, bj = sg % p.blocksN;
    int iacc[16][2];
    uint racc[16][2];
    for (uint t = 0; t < 16; t++) { iacc[t][0] = 0; iacc[t][1] = 0; racc[t][0] = 0; racc[t][1] = 0; }
    uint kf = 0;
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
        // kcO is uniform: the whole threadgroup takes this branch together.
        if (k1 - kf >= p.kcO || k1 >= p.Kp) {
            int md = (int)p.mod;
            for (uint t = 0; t < 16; t++) {
                for (uint e = 0; e < 2; e++) {
                    int v = iacc[t][e] % md;
                    if (v < 0) v += md;
                    racc[t][e] = (racc[t][e] + (uint)v) % p.mod;
                    iacc[t][e] = 0;
                }
            }
            kf = k1;
        }
    }
    if (!live) return;
    for (uint t = 0; t < 16; t++) {
        for (uint e = 0; e < 2; e++) {
            uint idx = lane * 2 + e;
            uint row = bi * 32 + (t / 4) * 8 + idx / 8;
            uint col = bj * 32 + (t % 4) * 8 + idx % 8;
            if (row < p.M && col < p.N) C[p.plane + row * p.N + col] = (ushort)racc[t][e];
        }
    }
}`

// batchSource returns the batch kernels for an operand type and a chunk. The
// struct P of mm is shared, so it is declared once here too.
func batchSource(typ string, kc int) string {
	const pDecl = "struct P { uint Kp; uint Np; uint blocksN; uint blocks; uint M; uint N; uint kcO; uint mod; uint plane; };\n"
	src := strings.Replace(batchKernelSource, "struct RP", pDecl+"struct RP", 1)
	return strings.NewReplacer("TYPE", typ, "KCHUNK", strconv.Itoa(kc)).Replace(src)
}
