/* q4_tp2_w10_hc_iu8.hip — TP=2 2-launch zero-spill FP16-wire P2P AllReduce + GFX12 INT8 WMMA HC (M=2..64). */
#define TF_WAVE 32
#define TF_MATRIX 1
#define TF_DOT2_BF16 1

#include "q4_w10_api.hpp"
#include "q4_tp2_hc_body.hpp"

namespace {

/* Launch 1: Lean R-WG x 256T coalesced uint4 FP16 P2P push -> immediate peer_flag[64] release. */
__global__ void __launch_bounds__(256) q4_tp2_hc_push_f16_k(
    const float *__restrict__ local_branch_f32,
    uint16_t *__restrict__ peer_recv_base,
    uint32_t *__restrict__ peer_flag,
    uint32_t *__restrict__ dev_epoch,
    uint32_t *__restrict__ dev_block_done,
    size_t slot_u16,
    uint32_t rows,
    const uint32_t *__restrict__ d_actual_M
) {
    __shared__ uint32_t sh_ep;
    const uint32_t tid = threadIdx.x;
    const uint32_t r = blockIdx.x;
    if (tid == 0u) {
        sh_ep = __scoped_atomic_load_n(dev_epoch + 40u, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) + 1u;
    }
    __syncthreads();
    const uint32_t ep = sh_ep;
    uint32_t act_r = rows;
    if (d_actual_M != nullptr) {
        const uint32_t am = *d_actual_M;
        if (am > 0u && am < act_r) act_r = am;
    }
    if (r < act_r) {
        const size_t p2p_off = (size_t)(ep & 1u) * slot_u16 + (slot_u16 - 262144u);
        const size_t i = (size_t)r * 256u + (size_t)tid;
        const float4 *src = reinterpret_cast<const float4 *>(local_branch_f32);
        uint4 *dst = reinterpret_cast<uint4 *>(peer_recv_base + p2p_off);
        const float4 a = src[2u * i], b = src[2u * i + 1u];
        const __half2 h0 = __floats2half2_rn(a.x, a.y), h1 = __floats2half2_rn(a.z, a.w);
        const __half2 h2 = __floats2half2_rn(b.x, b.y), h3 = __floats2half2_rn(b.z, b.w);
        dst[i] = make_uint4(*reinterpret_cast<const uint32_t *>(&h0), *reinterpret_cast<const uint32_t *>(&h1),
                            *reinterpret_cast<const uint32_t *>(&h2), *reinterpret_cast<const uint32_t *>(&h3));
    }
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    __syncthreads();
    if (tid == 0u) {
        const uint32_t prev = __scoped_atomic_fetch_add(
            dev_block_done + 4u, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        if (prev == rows - 1u) {
            __scoped_atomic_store_n(dev_block_done + 4u, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            __atomic_thread_fence(__ATOMIC_RELEASE);
            __atomic_store_n(peer_flag + 64u, ep, __ATOMIC_RELEASE);
        }
    }
}

} /* anonymous namespace */

#if TF_DEVICE_WMMA_GFX12
#define Q4_DEF_HC_WAIT_IU8(M_) \
    extern "C" __global__ void __launch_bounds__(512) q4_tp2_hc_wait_iu8_m##M_##_k(const q4_tp2_hc::Tp2HcWaitIu8Args a) { q4_tp2_hc::tp2_hc_wait_iu8_body<M_, false, false>(a); } \
    extern "C" __global__ void __launch_bounds__(512) q4_tp2_hc_wait_iu8_m##M_##_tap_k(const q4_tp2_hc::Tp2HcWaitIu8Args a) { q4_tp2_hc::tp2_hc_wait_iu8_body<M_, true, false>(a); }
extern "C" __global__ void __launch_bounds__(512) q4_tp2_hc_wait_iu8_m8_router_k(const q4_tp2_hc::Tp2HcWaitIu8Args a) { q4_tp2_hc::tp2_hc_wait_iu8_body<8, false, true, false>(a); }
extern "C" __global__ void __launch_bounds__(512) q4_tp2_hc_wait_iu8_m16_router_k(const q4_tp2_hc::Tp2HcWaitIu8Args a) { q4_tp2_hc::tp2_hc_wait_iu8_body<16, false, true, false>(a); }
extern "C" __global__ void __launch_bounds__(512) q4_tp2_out_hc_router_m8_k(const q4_tp2_hc::Tp2HcWaitIu8Args a) { q4_tp2_hc::tp2_hc_wait_iu8_body<8, false, true, true>(a); }
extern "C" __global__ void __launch_bounds__(512) q4_tp2_out_hc_router_m16_k(const q4_tp2_hc::Tp2HcWaitIu8Args a) { q4_tp2_hc::tp2_hc_wait_iu8_body<16, false, true, true>(a); }
extern "C" __global__ void __launch_bounds__(512) q4_tp2_hc_wait_w128_m8_k(const q4_tp2_hc::Tp2HcWaitIu8Args a, const q4_tp2_hc::Tp2HcW128ProjArgs p) { q4_tp2_hc::tp2_hc_wait_w128_body<8, false>(a, p); }
extern "C" __global__ void __launch_bounds__(512) q4_tp2_hc_wait_w128_m8_tap_k(const q4_tp2_hc::Tp2HcWaitIu8Args a, const q4_tp2_hc::Tp2HcW128ProjArgs p) { q4_tp2_hc::tp2_hc_wait_w128_body<8, true>(a, p); }
extern "C" __global__ void __launch_bounds__(512) q4_tp2_hc_wait_w128_m16_k(const q4_tp2_hc::Tp2HcWaitIu8Args a, const q4_tp2_hc::Tp2HcW128ProjArgs p) { q4_tp2_hc::tp2_hc_wait_w128_body<16, false>(a, p); }
extern "C" __global__ void __launch_bounds__(512) q4_tp2_hc_wait_w128_m16_tap_k(const q4_tp2_hc::Tp2HcWaitIu8Args a, const q4_tp2_hc::Tp2HcW128ProjArgs p) { q4_tp2_hc::tp2_hc_wait_w128_body<16, true>(a, p); }
extern "C" __global__ void __launch_bounds__(512) q4_tp2_hc_noar_w128_m8_k(const q4_tp2_hc::Tp2HcWaitIu8Args a, const q4_tp2_hc::Tp2HcW128ProjArgs p) { q4_tp2_hc::tp2_hc_noar_w128_body<8>(a, p); }
extern "C" __global__ void __launch_bounds__(512) q4_tp2_hc_noar_w128_m16_k(const q4_tp2_hc::Tp2HcWaitIu8Args a, const q4_tp2_hc::Tp2HcW128ProjArgs p) { q4_tp2_hc::tp2_hc_noar_w128_body<16>(a, p); }
#else
#define Q4_DEF_HC_WAIT_IU8(M_) \
    extern "C" __global__ void __launch_bounds__(512) q4_tp2_hc_wait_iu8_m##M_##_k(const q4_tp2_hc::Tp2HcWaitIu8Args a) { (void)a; __builtin_trap(); } \
    extern "C" __global__ void __launch_bounds__(512) q4_tp2_hc_wait_iu8_m##M_##_tap_k(const q4_tp2_hc::Tp2HcWaitIu8Args a) { (void)a; __builtin_trap(); }
#define Q4_DEF_HC_RTR_STUB(NAME) extern "C" __global__ void __launch_bounds__(512) NAME(const q4_tp2_hc::Tp2HcWaitIu8Args a) { (void)a; __builtin_trap(); }
Q4_DEF_HC_RTR_STUB(q4_tp2_hc_wait_iu8_m8_router_k) Q4_DEF_HC_RTR_STUB(q4_tp2_hc_wait_iu8_m16_router_k)
Q4_DEF_HC_RTR_STUB(q4_tp2_out_hc_router_m8_k) Q4_DEF_HC_RTR_STUB(q4_tp2_out_hc_router_m16_k)
#undef Q4_DEF_HC_RTR_STUB
#define Q4_DEF_HC_W128_STUB(NAME) extern "C" __global__ void __launch_bounds__(512) NAME(const q4_tp2_hc::Tp2HcWaitIu8Args a, const q4_tp2_hc::Tp2HcW128ProjArgs p) { (void)a; (void)p; __builtin_trap(); }
Q4_DEF_HC_W128_STUB(q4_tp2_hc_wait_w128_m8_k) Q4_DEF_HC_W128_STUB(q4_tp2_hc_wait_w128_m8_tap_k)
Q4_DEF_HC_W128_STUB(q4_tp2_hc_wait_w128_m16_k) Q4_DEF_HC_W128_STUB(q4_tp2_hc_wait_w128_m16_tap_k)
Q4_DEF_HC_W128_STUB(q4_tp2_hc_noar_w128_m8_k) Q4_DEF_HC_W128_STUB(q4_tp2_hc_noar_w128_m16_k)
#undef Q4_DEF_HC_W128_STUB
#endif
Q4_DEF_HC_WAIT_IU8(8) Q4_DEF_HC_WAIT_IU8(16) Q4_DEF_HC_WAIT_IU8(32) Q4_DEF_HC_WAIT_IU8(64)
#undef Q4_DEF_HC_WAIT_IU8

static inline size_t q4_hc_align256(size_t n) { return (n + 255u) & ~size_t(255u); }

static void q4_tp2_hc_ar_norm_gates_mix_iu8_impl(
    void *h_inout, const float *local_branch_f32, const void *inj_in, void *x_out,
    int8_t *x_q, float *x_sc, const float *scale, const Q4W10HcWeights *w,
    void *act, void *inj_out, void *mixed, void *hc_work, float eps,
    uint16_t *peer_recv_base, const uint16_t *local_recv_base,
    uint32_t *peer_flag, uint32_t *local_flag, uint32_t *dev_epoch, uint32_t *dev_block_done,
    uint32_t rank, size_t slot_u16, uint32_t rows, int already_pushed, const uint32_t *d_actual_M,
    uint16_t *const *tap_rings, const uint32_t *tap_pos, uint32_t tap_slot,
    const uint16_t *w_router_packed, float *router_part, float *router_y_out, Q4W10Scratch *sc,
    int8_t *mixed_q, float *mixed_sc,
    const int8_t *out_x_q, const float *out_x_sc, const void *out_w, const uint16_t *out_sc,
    hipStream_t stream
) {
    if (!already_pushed && out_w == nullptr) {
        q4_tp2_hc_push_f16_k<<<rows, 256u, 0, stream>>>(
            local_branch_f32, peer_recv_base, peer_flag, dev_epoch, dev_block_done, slot_u16, rows, d_actual_M);
    }
    q4_tp2_hc::Tp2HcWaitIu8Args a{};
    a.h = static_cast<uint16_t *>(h_inout); a.local_branch_f32 = local_branch_f32;
    a.inj_in = static_cast<const uint16_t *>(inj_in); a.x_out = static_cast<uint16_t *>(x_out);
    a.x_q = x_q; a.x_sc = x_sc; a.scale = scale;
    a.dn_q = w->dn_q; a.dn_sc = w->dn_sc; a.up_q = w->up_q; a.up_sc = w->up_sc;
    a.act = static_cast<uint16_t *>(act); a.inj_out = static_cast<uint16_t *>(inj_out);
    a.mixed = static_cast<uint16_t *>(mixed); a.work = hc_work;
    a.local_recv_base = local_recv_base; a.local_flag = local_flag; a.dev_epoch = dev_epoch;
    a.d_actual_M = d_actual_M; a.tap_rings = tap_rings; a.tap_pos = tap_pos; a.tap_slot = tap_slot;
    a.rank = rank; a.slot_u16 = slot_u16; a.eps = eps; a.rows = (int)rows; a.n_down = (int)w->n_down;
    a.mixed_q = mixed_q; a.mixed_sc = mixed_sc;
    if (w_router_packed != nullptr && router_part != nullptr && router_y_out != nullptr && sc != nullptr && rows <= 16u) {
        const uint32_t pairs = rows * 9u;
        const uint32_t grid_y = (257u < 1u + rows * 8u) ? 257u : (1u + rows * 8u);
        size_t off = 0u;
        a.w_router_packed = w_router_packed;
        a.router_part = router_part;
        a.router_y_out = router_y_out;
        a.router_wts = reinterpret_cast<float *>(sc->arena + off); off += q4_hc_align256(pairs * sizeof(float));
        a.router_members = reinterpret_cast<int *>(sc->arena + off); off += q4_hc_align256(pairs * sizeof(int));
        a.router_work_items = reinterpret_cast<uint32_t *>(sc->arena + off); off += q4_hc_align256(grid_y * sizeof(uint32_t));
        a.router_work_meta = reinterpret_cast<int *>(sc->arena + off);
        a.router_done = &sc->exl3_flags[16320u];
        if (out_w != nullptr && out_sc != nullptr && out_x_q != nullptr && out_x_sc != nullptr) {
            a.out_x_q = out_x_q; a.out_x_sc = out_x_sc; a.out_w = out_w; a.out_sc = out_sc;
            a.out_branch_f32 = const_cast<float *>(local_branch_f32);
            a.peer_recv_base = peer_recv_base; a.peer_flag = peer_flag; a.dev_block_done = dev_block_done;
            if (rows <= 8u) q4_tp2_out_hc_router_m8_k<<<64u, 512u, 0, stream>>>(a);
            else            q4_tp2_out_hc_router_m16_k<<<64u, 512u, 0, stream>>>(a);
            return;
        }
        if (rows <= 8u) q4_tp2_hc_wait_iu8_m8_router_k<<<64u, 512u, 0, stream>>>(a);
        else            q4_tp2_hc_wait_iu8_m16_router_k<<<64u, 512u, 0, stream>>>(a);
        return;
    }
    if (tap_rings != nullptr) {
        if (rows <= 8u)       q4_tp2_hc_wait_iu8_m8_tap_k<<<64u, 512u, 0, stream>>>(a);
        else if (rows <= 16u) q4_tp2_hc_wait_iu8_m16_tap_k<<<64u, 512u, 0, stream>>>(a);
        else if (rows <= 32u) q4_tp2_hc_wait_iu8_m32_tap_k<<<64u, 512u, 0, stream>>>(a);
        else                  q4_tp2_hc_wait_iu8_m64_tap_k<<<64u, 512u, 0, stream>>>(a);
    } else if (rows <= 8u) q4_tp2_hc_wait_iu8_m8_k<<<64u, 512u, 0, stream>>>(a);
    else if (rows <= 16u)  q4_tp2_hc_wait_iu8_m16_k<<<64u, 512u, 0, stream>>>(a);
    else if (rows <= 32u)  q4_tp2_hc_wait_iu8_m32_k<<<64u, 512u, 0, stream>>>(a);
    else                   q4_tp2_hc_wait_iu8_m64_k<<<64u, 512u, 0, stream>>>(a);
}

void q4_tp2_hc_ar_norm_gates_mix_iu8(
    void *h_inout, const float *local_branch_f32, const void *inj_in, void *x_out, int8_t *x_q, float *x_sc,
    const float *scale, const Q4W10HcWeights *w, void *act, void *inj_out, void *mixed, void *hc_work, float eps,
    uint16_t *peer_recv_base, const uint16_t *local_recv_base, uint32_t *peer_flag, uint32_t *local_flag,
    uint32_t *dev_epoch, uint32_t *dev_block_done, uint32_t rank, size_t slot_u16, uint32_t rows, hipStream_t stream
) {
    q4_tp2_hc_ar_norm_gates_mix_iu8_impl(h_inout, local_branch_f32, inj_in, x_out, x_q, x_sc, scale, w, act, inj_out, mixed, hc_work,
        eps, peer_recv_base, local_recv_base, peer_flag, local_flag, dev_epoch, dev_block_done, rank, slot_u16, rows,
        0, nullptr, nullptr, nullptr, 0u, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, stream);
}

void q4_tp2_hc_ar_norm_gates_mix_iu8_pushed(
    void *h_inout, const float *local_branch_f32, const void *inj_in, void *x_out, int8_t *x_q, float *x_sc,
    const float *scale, const Q4W10HcWeights *w, void *act, void *inj_out, void *mixed, void *hc_work, float eps,
    uint16_t *peer_recv_base, const uint16_t *local_recv_base, uint32_t *peer_flag, uint32_t *local_flag,
    uint32_t *dev_epoch, uint32_t *dev_block_done, uint32_t rank, size_t slot_u16, uint32_t rows, int already_pushed,
    const uint32_t *d_actual_M, uint16_t *const *tap_rings, const uint32_t *tap_pos, uint32_t tap_slot,
    int8_t *mixed_q, float *mixed_sc, hipStream_t stream
) {
    q4_tp2_hc_ar_norm_gates_mix_iu8_impl(h_inout, local_branch_f32, inj_in, x_out, x_q, x_sc, scale, w, act, inj_out, mixed, hc_work,
        eps, peer_recv_base, local_recv_base, peer_flag, local_flag, dev_epoch, dev_block_done, rank, slot_u16, rows,
        already_pushed, d_actual_M, tap_rings, tap_pos, tap_slot, nullptr, nullptr, nullptr, nullptr, mixed_q, mixed_sc,
        nullptr, nullptr, nullptr, nullptr, stream);
}

void q4_tp2_hc_ar_norm_gates_mix_iu8_router(
    void *h_inout, const float *local_branch_f32, const void *inj_in, void *x_out, int8_t *x_q, float *x_sc,
    const float *scale, const Q4W10HcWeights *w, void *act, void *inj_out, void *mixed, void *hc_work, float eps,
    uint16_t *peer_recv_base, const uint16_t *local_recv_base, uint32_t *peer_flag, uint32_t *local_flag,
    uint32_t *dev_epoch, uint32_t *dev_block_done, uint32_t rank, size_t slot_u16, uint32_t rows, int already_pushed,
    const uint32_t *d_actual_M, const uint16_t *w_router_packed, float *router_part, float *router_y_out, Q4W10Scratch *sc,
    const int8_t *out_x_q, const float *out_x_sc, const void *out_w, const uint16_t *out_sc, hipStream_t stream
) {
    q4_tp2_hc_ar_norm_gates_mix_iu8_impl(h_inout, local_branch_f32, inj_in, x_out, x_q, x_sc, scale, w, act, inj_out, mixed, hc_work,
        eps, peer_recv_base, local_recv_base, peer_flag, local_flag, dev_epoch, dev_block_done, rank, slot_u16, rows,
        already_pushed, d_actual_M, nullptr, nullptr, 0u, w_router_packed, router_part, router_y_out, sc, nullptr, nullptr,
        out_x_q, out_x_sc, out_w, out_sc, stream);
}

void q4_tp2_hc_ar_w128_pushed(
    void *h_inout, const float *local_branch_f32, const void *inj_in, void *x_out, int8_t *x_q, float *x_sc,
    const float *scale, const Q4W10HcWeights *w, void *act, void *inj_out, void *mixed, void *hc_work, float eps,
    uint16_t *peer_recv_base, const uint16_t *local_recv_base, uint32_t *peer_flag, uint32_t *local_flag,
    uint32_t *dev_epoch, uint32_t *dev_block_done, uint32_t rank, size_t slot_u16, uint32_t rows, int already_pushed,
    int no_ar, const uint32_t *d_actual_M, uint16_t *const *tap_rings, const uint32_t *tap_pos, uint32_t tap_slot,
    int8_t *mixed_q, float *mixed_sc,
    const void *const *pw, const uint16_t *const *psc, uint16_t *const *py, const uint32_t *pN, uint32_t pcount,
    uint32_t *ahc_done, hipStream_t stream
) {
    if (!no_ar && !already_pushed) {
        q4_tp2_hc_push_f16_k<<<rows, 256u, 0, stream>>>(
            local_branch_f32, peer_recv_base, peer_flag, dev_epoch, dev_block_done, slot_u16, rows, d_actual_M);
    }
    q4_tp2_hc::Tp2HcWaitIu8Args a{};
    a.h = static_cast<uint16_t *>(h_inout); a.local_branch_f32 = local_branch_f32;
    a.inj_in = static_cast<const uint16_t *>(inj_in); a.x_out = static_cast<uint16_t *>(x_out);
    a.x_q = x_q; a.x_sc = x_sc; a.scale = scale;
    a.dn_q = w->dn_q; a.dn_sc = w->dn_sc; a.up_q = w->up_q; a.up_sc = w->up_sc;
    a.act = static_cast<uint16_t *>(act); a.inj_out = static_cast<uint16_t *>(inj_out);
    a.mixed = static_cast<uint16_t *>(mixed); a.work = hc_work;
    a.local_recv_base = local_recv_base; a.local_flag = local_flag; a.dev_epoch = dev_epoch;
    a.d_actual_M = d_actual_M; a.tap_rings = tap_rings; a.tap_pos = tap_pos; a.tap_slot = tap_slot;
    a.rank = rank; a.slot_u16 = slot_u16; a.eps = eps; a.rows = (int)rows; a.n_down = (int)w->n_down;
    a.mixed_q = mixed_q; a.mixed_sc = mixed_sc;

    q4_tp2_hc::Tp2HcW128ProjArgs p{};
    p.count = pcount;
    p.ahc_done = ahc_done;
    p.pair_off[0] = 0u;
    for (uint32_t i = 0u; i < pcount && i < 4u; ++i) {
        p.w[i] = pw[i]; p.sc[i] = psc[i]; p.y[i] = py[i]; p.N[i] = pN[i];
        p.pair_off[i + 1u] = p.pair_off[i] + (pN[i] >> 5u);
    }
    if (no_ar) {
        if (rows <= 8u) q4_tp2_hc_noar_w128_m8_k<<<64u, 512u, 0, stream>>>(a, p);
        else            q4_tp2_hc_noar_w128_m16_k<<<64u, 512u, 0, stream>>>(a, p);
    } else if (tap_rings != nullptr) {
        if (rows <= 8u) q4_tp2_hc_wait_w128_m8_tap_k<<<64u, 512u, 0, stream>>>(a, p);
        else            q4_tp2_hc_wait_w128_m16_tap_k<<<64u, 512u, 0, stream>>>(a, p);
    } else {
        if (rows <= 8u) q4_tp2_hc_wait_w128_m8_k<<<64u, 512u, 0, stream>>>(a, p);
        else            q4_tp2_hc_wait_w128_m16_k<<<64u, 512u, 0, stream>>>(a, p);
    }
}
