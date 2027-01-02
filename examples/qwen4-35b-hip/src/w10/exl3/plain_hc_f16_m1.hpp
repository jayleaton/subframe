// GFX12 Native FP16 WMMA one-launch M=1 fused hc_norm + W_down + gates + W_up + mix
// (dims=2048, streams=4, low=256). Zero INT8 weight/activation quantization, zero scales,
// 100% 512B coalesced wave bursts, earliest-arriver inject tail, single-round-trip mix.

#pragma once

#include <cstdint>

namespace tf_exl3 {

struct HcF16M1Args {
    const void*     h_in;
    const void*     branch;
    const void*     inj_in;
    void*           h_out;
    void*           x_out;
    const float*    scale;
    const uint16_t* dn_f16;
    const uint16_t* up_f16;
    void*           act;
    void*           inj_out;
    void*           mixed;
    void*           work;
    float           eps;
    int             n_down;
};

#if TF_DEVICE_WMMA_GFX12

typedef _Float16 hc_f16x8 __attribute__((ext_vector_type(8)));
typedef float hc_f32x8 __attribute__((ext_vector_type(8)));

template <int Kind>
__device__ __forceinline__ float round_k(float v) {
    if constexpr (Kind == 2) return bf16_to_float(float_to_bf16(v));
    return __half2float(__float2half_rn(v));
}

template <int Kind>
__device__ __forceinline__ void hc_fuse_unpack8(u32x4 v, float (&out)[8]) {
    if constexpr (Kind == 2) {
        unpack_bf16x8(v, out);
    } else {
        unpack_f16x8(v, out);
    }
}

template <int Kind>
__device__ __forceinline__ u32x4 hc_fuse_pack8(const float (&v)[8]) {
    u32x4 po;
    if constexpr (Kind == 2) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            po[j] = static_cast<uint32_t>(float_to_bf16(v[2 * j])) |
                    (static_cast<uint32_t>(float_to_bf16(v[2 * j + 1])) << 16);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            po[j] = __builtin_bit_cast(uint32_t, __float22half2_rn(make_float2(v[2 * j], v[2 * j + 1])));
        }
    }
    return po;
}

template <int Kind>
__device__ __forceinline__ float hc_fuse_from_u16(uint16_t b) {
    if constexpr (Kind == 2) return bf16_to_float(b);
    return __half2float(__builtin_bit_cast(__half, b));
}

template <int Kind>
__device__ __forceinline__ uint16_t hc_fuse_to_u16(float v) {
    if constexpr (Kind == 2) return float_to_bf16(v);
    return __builtin_bit_cast(uint16_t, __float2half_rn(v));
}

__device__ __forceinline__ float4 hc_fuse_add4(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

template <int Kind>
__device__ __forceinline__ uint16_t hc_fuse_mix_one(
    float g0, float g1, float g2, float g3,
    uint16_t x0, uint16_t x1, uint16_t x2, uint16_t x3
) {
    auto term = [](float gv, uint16_t xh) -> float {
        const float gate = __builtin_amdgcn_rcpf(1.0f + __expf(-gv));
        return gate * ((Kind == 2) ? bf16_to_float(xh) : __half2float(__builtin_bit_cast(__half, xh)));
    };
    const float total = (term(g0, x0) + term(g1, x1)) + (term(g2, x2) + term(g3, x3));
    return (Kind == 2) ? float_to_bf16(total * 0.25f)
                       : __builtin_bit_cast(uint16_t, __float2half_rn(total * 0.25f));
}

__device__ __forceinline__ uint16_t hc_f32_to_f16_clamped(float v) {
    return __builtin_bit_cast(uint16_t, __float2half_rn(fminf(fmaxf(v, -65504.0f), 65504.0f)));
}

__device__ __forceinline__ u32x4 hc_pack8_f16(const float (&v)[8]) {
    u32x4 po;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float a = fminf(fmaxf(v[2 * j], -65504.0f), 65504.0f);
        const float b = fminf(fmaxf(v[2 * j + 1], -65504.0f), 65504.0f);
        po[j] = __builtin_bit_cast(uint32_t, __float22half2_rn(make_float2(a, b)));
    }
    return po;
}

__device__ __forceinline__ uint16_t hc_mix_one_f16(
    float g0, float g1, float g2, float g3,
    uint16_t x0, uint16_t x1, uint16_t x2, uint16_t x3
) {
    auto term = [](float gv, uint16_t xh) -> float {
        const float gate = __builtin_amdgcn_rcpf(1.0f + __expf(-gv));
        return gate * __half2float(__builtin_bit_cast(__half, xh));
    };
    const float total = (term(g0, x0) + term(g1, x1)) + (term(g2, x2) + term(g3, x3));
    return float_to_bf16(total * 0.25f);
}

// Grid (16, 2, 1) x 1024T (32 waves/WG): 32 WGs saturate all 32 R9700 WGPs, 0 VGPR spills.
// W_down (4.2 MiB) shares across q=0,1 in MALL; W_up streams via nontemporal loads.
template <int DIMS, int STREAMS, int LOW>
__device__ __forceinline__ void hc_norm_gates_mix_f16_m1_body(const HcF16M1Args& a) {
    constexpr int DIMS_Q = DIMS / 2;
    constexpr int ROWS_Q = DIMS_Q * STREAMS;
    constexpr int STRIDE_P = ROWS_Q + 32;
    constexpr int STRIDE_P4 = STRIDE_P / 4;

    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int p = blockIdx.x;
    const int q = blockIdx.y;
    const int col0 = p * 16;
    const int d_base = q * DIMS_Q;
    const bool has_b = (a.branch != nullptr && a.inj_in != nullptr);
    const bool write_hx = (p == 0 && q == 0);

    unsigned int* flags = static_cast<unsigned int*>(a.work);
    float* up_part = reinterpret_cast<float*>(static_cast<uint8_t*>(a.work) + 512);

    __shared__ __attribute__((aligned(16))) uint16_t sm_x[STREAMS][DIMS];
    __shared__ int sm_rank;
    __shared__ union {
        float sq[STREAMS][8];
        __attribute__((aligned(16))) float red[16][36];
        struct {
            __attribute__((aligned(16))) uint16_t buf[32][256];
            float red[32];
        } inj;
        __attribute__((aligned(16))) float g[STREAMS][DIMS_Q];
    } sm_u;

    // 1) Norm: all 1024T norm all 4 streams in parallel; store exact FP16 in sm_x & BF16 in x_out.
    {
        const int s = tid >> 8;
        const int dt = tid & 255;
        const int dn = dt * 8;
        const int nw = dt >> 5;
        const int nlane = dt & 31;
        const long long base = (long long)s * DIMS + dn;
        float v[8];
        hc_fuse_unpack8<2>(*gl(reinterpret_cast<const u32x4*>(static_cast<const uint16_t*>(a.h_in) + base)), v);
        if (has_b) {
            float bv[8];
            hc_fuse_unpack8<2>(*gl(reinterpret_cast<const u32x4*>(static_cast<const uint16_t*>(a.branch) + dn)), bv);
            const float inj = bf16_to_float(static_cast<const uint16_t*>(a.inj_in)[s]);
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = round_k<2>(fmaf(bv[j], inj, v[j]));
            if (write_hx && a.h_out != nullptr) {
                *reinterpret_cast<u32x4*>(static_cast<uint16_t*>(a.h_out) + base) = hc_fuse_pack8<2>(v);
            }
        }
        float sq = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) sq += v[2 * k] * v[2 * k] + v[2 * k + 1] * v[2 * k + 1];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor(sq, off, 32);
        if (nlane == 0) sm_u.sq[s][nw] = sq;
        const float4 sc0 = *gl(reinterpret_cast<const float4*>(a.scale + base));
        const float4 sc1 = *gl(reinterpret_cast<const float4*>(a.scale + base + 4));
        __syncthreads();
        float total = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) total += sm_u.sq[s][w];
        const float rinv = rsqrtf(total / static_cast<float>(DIMS) + a.eps);
        const float sc[8] = {sc0.x, sc0.y, sc0.z, sc0.w, sc1.x, sc1.y, sc1.z, sc1.w};
        float xf[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) xf[j] = (v[j] * rinv) * sc[j];
        *reinterpret_cast<u32x4*>(&sm_x[s][dn]) = hc_pack8_f16(xf);
        if (write_hx && a.x_out != nullptr) {
            *reinterpret_cast<u32x4*>(static_cast<uint16_t*>(a.x_out) + base) = hc_fuse_pack8<2>(xf);
        }
    }

    // 2) Packed native FP16 W_down WMMA: 16 contiguous 512B bursts/wave, zero scales.
    const int s_w = wave >> 3;
    const int w_in = wave & 7;
    const int wm_c = lane & 15;
    const int wm_h = lane >> 4;
    const u32x4* dn_wave = reinterpret_cast<const u32x4*>(a.dn_f16)
                         + ((long long)p * 512 + wave * 16) * 32;
    const u32x4* up_wave = reinterpret_cast<const u32x4*>(a.up_f16)
                         + ((long long)q * 16 + p) * 8192 + (long long)wave * 256;

    u32x4 pw0 = *gl(dn_wave + 0 * 32 + lane);
    u32x4 pw1 = *gl(dn_wave + 1 * 32 + lane);
    __syncthreads();

    u32x4 u0 = u32x4{}, u1 = u32x4{};
    hc_f32x8 acc = hc_f32x8{};
#pragma clang loop unroll(disable)
    for (int pair = 0; pair < 8; ++pair) {
        const u32x4 cur0 = pw0, cur1 = pw1;
        if (pair + 1 < 8) {
            pw0 = *gl(dn_wave + ((pair + 1) * 2 + 0) * 32 + lane);
            pw1 = *gl(dn_wave + ((pair + 1) * 2 + 1) * 32 + lane);
        } else {
            u0 = __builtin_nontemporal_load(gl(up_wave + 0 * 32 + lane));
            u1 = __builtin_nontemporal_load(gl(up_wave + 1 * 32 + lane));
        }
        const int k_in_s = w_in * 256 + pair * 32;
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
            *reinterpret_cast<const hc_f16x8*>(&sm_x[s_w][k_in_s + 0 + 8 * wm_h]),
            __builtin_bit_cast(hc_f16x8, cur0), acc);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
            *reinterpret_cast<const hc_f16x8*>(&sm_x[s_w][k_in_s + 16 + 8 * wm_h]),
            __builtin_bit_cast(hc_f16x8, cur1), acc);
    }

    if (wm_h == 0) sm_u.red[wm_c][wave] = acc[0];
    __syncthreads();

    uint16_t h_mine = 0;
    if (wm_h == 0) {
        const float4* rc = reinterpret_cast<const float4*>(&sm_u.red[wm_c][0]);
        float st[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float4 v0 = rc[s * 2 + 0];
            const float4 v1 = rc[s * 2 + 1];
            st[s] = ((v0.x + v0.y) + (v0.z + v0.w)) + ((v1.x + v1.y) + (v1.z + v1.w));
        }
        const float sum = (st[0] + st[1]) + (st[2] + st[3]);
        const float sv = silu(sum * 0.25f);
        h_mine = hc_f32_to_f16_clamped(sv);
        if (wave == 0 && q == 0 && a.act != nullptr) static_cast<uint16_t*>(a.act)[col0 + wm_c] = float_to_bf16(sv);
    }
    uint16_t xa_u16[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) xa_u16[j] = static_cast<uint16_t>(__shfl(static_cast<int>(h_mine), 8 * wm_h + j, 32));
    const hc_f16x8 xa = *reinterpret_cast<const hc_f16x8*>(xa_u16);

    // 3) Packed native FP16 W_up WMMA: 4 dp pairs x 2 tiles (nontemporal loads preserve dn_f16 in MALL).
    const int d_up0 = w_in * 128;
    float* dst_p = up_part + ((long long)q * 16 + p) * STRIDE_P + s_w * DIMS_Q;
    u32x4 ua = u0, ub = u1;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const u32x4 ca = ua, cb = ub;
        if (t + 1 < 4) {
            ua = __builtin_nontemporal_load(gl(up_wave + ((t + 1) * 2 + 0) * 32 + lane));
            ub = __builtin_nontemporal_load(gl(up_wave + ((t + 1) * 2 + 1) * 32 + lane));
        }
        const hc_f32x8 da = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
            xa, __builtin_bit_cast(hc_f16x8, ca), hc_f32x8{});
        const hc_f32x8 db = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
            xa, __builtin_bit_cast(hc_f16x8, cb), hc_f32x8{});
        const float db_hi = __shfl(db[0], wm_c, 32);
        dst_p[d_up0 + t * 32 + lane] = (wm_h == 0) ? da[0] : db_hi;
    }

    __syncthreads();
    if (tid == 0) {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        const unsigned int prev = __scoped_atomic_fetch_add(flags + q, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        sm_rank = static_cast<int>(prev);
        if (prev == 15u) __scoped_atomic_store_n(flags + q, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    __syncthreads();

    // Earliest two arrivers per half q compute the 4 inject rows (256..259) in native FP16.
    const int rank = sm_rank;
    if (rank < 2) {
        const int inj_idx = q * 2 + rank;
        if ((LOW + inj_idx) < a.n_down && a.inj_out != nullptr) {
            const int k_wave = s_w * DIMS + w_in * 256;
            const uint16_t* ip = a.dn_f16 + (long long)(LOW + inj_idx) * (DIMS * STREAMS) + k_wave;
            *reinterpret_cast<u32x4*>(&sm_u.inj.buf[wave][lane * 8]) =
                __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(ip + lane * 8)));
            __builtin_amdgcn_wave_barrier();
            hc_f32x8 d_inj = hc_f32x8{};
#pragma unroll
            for (int kk = 0; kk < 16; ++kk) {
                const int koff = kk * 16 + 8 * wm_h;
                const hc_f16x8 xa_i = *reinterpret_cast<const hc_f16x8*>(&sm_x[s_w][w_in * 256 + koff]);
                const hc_f16x8 wi = (wm_c == 0)
                    ? *reinterpret_cast<const hc_f16x8*>(&sm_u.inj.buf[wave][koff])
                    : hc_f16x8{0, 0, 0, 0, 0, 0, 0, 0};
                d_inj = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa_i, wi, d_inj);
            }
            if (lane == 0) sm_u.inj.red[wave] = d_inj[0];
            __syncthreads();
            if (tid == 0) {
                float st[4];
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const float w01 = sm_u.inj.red[s * 8 + 0] + sm_u.inj.red[s * 8 + 1];
                    const float w23 = sm_u.inj.red[s * 8 + 2] + sm_u.inj.red[s * 8 + 3];
                    const float w45 = sm_u.inj.red[s * 8 + 4] + sm_u.inj.red[s * 8 + 5];
                    const float w67 = sm_u.inj.red[s * 8 + 6] + sm_u.inj.red[s * 8 + 7];
                    st[s] = (w01 + w23) + (w45 + w67);
                }
                const float sum = (st[0] + st[1]) + (st[2] + st[3]);
                static_cast<uint16_t*>(a.inj_out)[inj_idx] = float_to_bf16(2.f * sigmoid(sum * 0.25f));
            }
        }
        return;
    }

    if (rank != 15) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

    // 4) Last arriver (rank==15): 16-way reduction (zero up_sc!) + sigmoid mix.
    const int s_out = tid >> 8;
    const int dl4 = tid & 255;
    const float4* base_q4 = reinterpret_cast<const float4*>(up_part + (long long)q * 16 * STRIDE_P);
    float4 tot = *gl(base_q4 + (long long)0 * STRIDE_P4 + tid);
#pragma unroll
    for (int pp = 1; pp < 16; ++pp) tot = hc_fuse_add4(tot, *gl(base_q4 + (long long)pp * STRIDE_P4 + tid));
    *reinterpret_cast<float4*>(&sm_u.g[s_out][dl4 * 4]) = tot;
    __syncthreads();

    static_cast<uint16_t*>(a.mixed)[d_base + tid] = hc_mix_one_f16(
        sm_u.g[0][tid], sm_u.g[1][tid], sm_u.g[2][tid], sm_u.g[3][tid],
        sm_x[0][d_base + tid], sm_x[1][d_base + tid], sm_x[2][d_base + tid], sm_x[3][d_base + tid]);
}

#endif  // TF_DEVICE_WMMA_GFX12

}  // namespace tf_exl3

extern "C" __global__ void __launch_bounds__(1024)
tf_exl3_hc_norm_gates_mix_f16_m1_b(const tf_exl3::HcF16M1Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::hc_norm_gates_mix_f16_m1_body<2048, 4, 256>(a);
#else
    (void)a;
    __builtin_trap();
#endif
}
