/*
 * lmf_cuda_loader.c — Runtime dlopen("libcuda.so.1") implementation for CUDA Driver API.
 */
#if !defined(_POSIX_C_SOURCE) && !defined(_GNU_SOURCE) && !defined(__APPLE__)
#define _POSIX_C_SOURCE 200809L
#endif

#include "lmf_cuda_loader.h"
#include "lmf_cuda_caps.h"

#include <dlfcn.h>
#include <string.h>

#if defined(__APPLE__)
#define LMF_CUDA_DEFAULT_LIB "libcuda.dylib"
#else
#define LMF_CUDA_DEFAULT_LIB "libcuda.so.1"
#endif

static void lmf_cuda_write_err(char *buf, size_t cap, const char *msg) {
    if (buf == NULL || cap == 0u) {
        return;
    }
    if (msg == NULL) {
        buf[0] = '\0';
        return;
    }
    size_t len = strlen(msg);
    if (len >= cap) {
        len = cap - 1u;
    }
    memcpy(buf, msg, len);
    buf[len] = '\0';
}

/* ISO C11 -Wpedantic-clean object-pointer to function-pointer symbol load. */
static int lmf_cuda_load_sym(
    void *dl_handle,
    const char *primary,
    const char *fallback,
    void *dst_fn_ptr
) {
    void *raw = dlsym(dl_handle, primary);
    if (raw == NULL && fallback != NULL) {
        raw = dlsym(dl_handle, fallback);
    }
    memcpy(dst_fn_ptr, &raw, sizeof(raw));
    return (raw != NULL) ? 1 : 0;
}

LmfStatus lmf_cuda_loader_open_path(
    const char *lib_path,
    LmfCudaDriver *out_drv,
    char *opt_err,
    size_t err_cap
) {
    if (out_drv == NULL) {
        lmf_cuda_write_err(opt_err, err_cap, "lmf_cuda_loader_open: out_drv is NULL");
        return LMF_ERR_INVALID_ARG;
    }
    memset(out_drv, 0, sizeof(*out_drv));
    lmf_cuda_write_err(opt_err, err_cap, "");

    const char *path = (lib_path != NULL && lib_path[0] != '\0') ? lib_path : LMF_CUDA_DEFAULT_LIB;
    void *handle = dlopen(path, RTLD_LAZY | RTLD_LOCAL);
    if (handle == NULL) {
        const char *dlerr = dlerror();
        lmf_cuda_write_err(opt_err, err_cap, (dlerr != NULL) ? dlerr : "CUDA driver library unavailable");
        return LMF_ERR_UNSUPPORTED;
    }

    int ok = 1;
    ok &= lmf_cuda_load_sym(handle, "cuInit", NULL, &out_drv->cuInit);
    ok &= lmf_cuda_load_sym(handle, "cuDriverGetVersion", NULL, &out_drv->cuDriverGetVersion);
    ok &= lmf_cuda_load_sym(handle, "cuDeviceGetCount", NULL, &out_drv->cuDeviceGetCount);
    ok &= lmf_cuda_load_sym(handle, "cuDeviceGet", NULL, &out_drv->cuDeviceGet);
    ok &= lmf_cuda_load_sym(handle, "cuDeviceGetName", NULL, &out_drv->cuDeviceGetName);
    ok &= lmf_cuda_load_sym(handle, "cuDeviceGetAttribute", NULL, &out_drv->cuDeviceGetAttribute);
    ok &= lmf_cuda_load_sym(handle, "cuDeviceTotalMem_v2", "cuDeviceTotalMem", &out_drv->cuDeviceTotalMem);
    ok &= lmf_cuda_load_sym(handle, "cuDeviceCanAccessPeer", NULL, &out_drv->cuDeviceCanAccessPeer);
    ok &= lmf_cuda_load_sym(handle, "cuCtxSetCurrent", NULL, &out_drv->cuCtxSetCurrent);
    ok &= lmf_cuda_load_sym(handle, "cuMemAlloc_v2", "cuMemAlloc", &out_drv->cuMemAlloc);
    ok &= lmf_cuda_load_sym(handle, "cuMemFree_v2", "cuMemFree", &out_drv->cuMemFree);
    ok &= lmf_cuda_load_sym(handle, "cuMemHostAlloc", NULL, &out_drv->cuMemHostAlloc);
    ok &= lmf_cuda_load_sym(handle, "cuMemFreeHost", NULL, &out_drv->cuMemFreeHost);
    ok &= lmf_cuda_load_sym(handle, "cuMemHostRegister_v2", "cuMemHostRegister", &out_drv->cuMemHostRegister);
    ok &= lmf_cuda_load_sym(handle, "cuMemHostUnregister", NULL, &out_drv->cuMemHostUnregister);
    ok &= lmf_cuda_load_sym(handle, "cuMemcpyHtoDAsync_v2", "cuMemcpyHtoDAsync", &out_drv->cuMemcpyHtoDAsync);
    ok &= lmf_cuda_load_sym(handle, "cuMemcpyDtoHAsync_v2", "cuMemcpyDtoHAsync", &out_drv->cuMemcpyDtoHAsync);
    ok &= lmf_cuda_load_sym(handle, "cuStreamSynchronize", NULL, &out_drv->cuStreamSynchronize);
    ok &= lmf_cuda_load_sym(handle, "cuLaunchKernel", NULL, &out_drv->cuLaunchKernel);
    ok &= lmf_cuda_load_sym(handle, "cuStreamBeginCapture_v2", "cuStreamBeginCapture", &out_drv->cuStreamBeginCapture);
    ok &= lmf_cuda_load_sym(handle, "cuStreamEndCapture", NULL, &out_drv->cuStreamEndCapture);
    ok &= lmf_cuda_load_sym(handle, "cuGraphInstantiateWithFlags", NULL, &out_drv->cuGraphInstantiateWithFlags);
    ok &= lmf_cuda_load_sym(handle, "cuGraphLaunch", NULL, &out_drv->cuGraphLaunch);
    ok &= lmf_cuda_load_sym(handle, "cuGraphExecDestroy", NULL, &out_drv->cuGraphExecDestroy);
    ok &= lmf_cuda_load_sym(handle, "cuGraphDestroy", NULL, &out_drv->cuGraphDestroy);

    /* Optional extended launch symbol (PDL attributes on CUDA 11.8+). */
    (void)lmf_cuda_load_sym(handle, "cuLaunchKernelEx", NULL, &out_drv->cuLaunchKernelEx);

    if (!ok) {
        (void)dlclose(handle);
        memset(out_drv, 0, sizeof(*out_drv));
        lmf_cuda_write_err(opt_err, err_cap, "required CUDA Driver API symbols missing");
        return LMF_ERR_UNSUPPORTED;
    }

    if (out_drv->cuInit(0u) != LMF_CU_SUCCESS) {
        (void)dlclose(handle);
        memset(out_drv, 0, sizeof(*out_drv));
        lmf_cuda_write_err(opt_err, err_cap, "cuInit(0) failed");
        return LMF_ERR_BACKEND;
    }

    int32_t drv_ver = 0;
    if (out_drv->cuDriverGetVersion(&drv_ver) == LMF_CU_SUCCESS) {
        out_drv->driver_version = drv_ver;
    }

    out_drv->dl_handle = handle;
    out_drv->loaded = 1u;
    return LMF_OK;
}

LmfStatus lmf_cuda_loader_open(LmfCudaDriver *out_drv, char *opt_err, size_t err_cap) {
    return lmf_cuda_loader_open_path(LMF_CUDA_DEFAULT_LIB, out_drv, opt_err, err_cap);
}

void lmf_cuda_loader_close(LmfCudaDriver *drv) {
    if (drv == NULL) {
        return;
    }
    if (drv->dl_handle != NULL) {
        (void)dlclose(drv->dl_handle);
    }
    memset(drv, 0, sizeof(*drv));
}

LmfStatus lmf_cuda_loader_probe_device(
    const LmfCudaDriver *drv,
    uint32_t device_index,
    LmfIsaCaps *out_isa,
    LmfDeviceCaps *out_dev,
    char *opt_err,
    size_t err_cap
) {
    if (drv == NULL || drv->loaded == 0u || out_isa == NULL || out_dev == NULL) {
        lmf_cuda_write_err(opt_err, err_cap, "CUDA driver not loaded or NULL output pointer");
        return LMF_ERR_INVALID_ARG;
    }

    int32_t count = 0;
    if (drv->cuDeviceGetCount(&count) != LMF_CU_SUCCESS || count <= 0 || device_index >= (uint32_t)count) {
        lmf_cuda_write_err(opt_err, err_cap, "CUDA device_index out of range");
        return LMF_ERR_INVALID_ARG;
    }

    LmfCuDevice dev = 0;
    if (drv->cuDeviceGet(&dev, (int32_t)device_index) != LMF_CU_SUCCESS) {
        lmf_cuda_write_err(opt_err, err_cap, "cuDeviceGet failed");
        return LMF_ERR_BACKEND;
    }

    int32_t major = 0;
    int32_t minor = 0;
    int32_t sm_count = 0;
    int32_t l2_size = 0;
    int32_t integrated = 0;
    size_t total_mem = 0u;
    char name_buf[64];
    memset(name_buf, 0, sizeof(name_buf));

    if (drv->cuDeviceGetAttribute(&major, LMF_CU_ATTR_COMPUTE_CAP_MAJOR, dev) != LMF_CU_SUCCESS
        || drv->cuDeviceGetAttribute(&minor, LMF_CU_ATTR_COMPUTE_CAP_MINOR, dev) != LMF_CU_SUCCESS) {
        lmf_cuda_write_err(opt_err, err_cap, "failed to query compute capability");
        return LMF_ERR_BACKEND;
    }
    (void)drv->cuDeviceGetAttribute(&sm_count, LMF_CU_ATTR_MULTIPROCESSOR_COUNT, dev);
    (void)drv->cuDeviceGetAttribute(&l2_size, LMF_CU_ATTR_L2_CACHE_SIZE, dev);
    (void)drv->cuDeviceGetAttribute(&integrated, LMF_CU_ATTR_INTEGRATED, dev);
    (void)drv->cuDeviceTotalMem(&total_mem, dev);
    (void)drv->cuDeviceGetName(name_buf, (int32_t)sizeof(name_buf), dev);
    name_buf[sizeof(name_buf) - 1u] = '\0';

    uint32_t p2p_ok = 0u;
    if (count > 1) {
        for (int32_t peer_idx = 0; peer_idx < count; ++peer_idx) {
            if ((uint32_t)peer_idx == device_index) {
                continue;
            }
            LmfCuDevice peer = 0;
            int32_t can_access = 0;
            if (drv->cuDeviceGet(&peer, peer_idx) == LMF_CU_SUCCESS
                && drv->cuDeviceCanAccessPeer(&can_access, dev, peer) == LMF_CU_SUCCESS
                && can_access != 0) {
                p2p_ok = 1u;
                break;
            }
        }
    }

    uint32_t sm_ver = lmf_cuda_sm_from_major_minor((uint32_t)major, (uint32_t)minor);
    uint32_t arch_var = (sm_ver >= 90u) ? 1u : 0u;
    LmfStatus st = lmf_cuda_fill_isa_caps_from_sm(sm_ver, arch_var, out_isa);
    if (st != LMF_OK) {
        lmf_cuda_write_err(opt_err, err_cap, "unsupported CUDA compute capability");
        return st;
    }

    LmfCudaRawDeviceProps props;
    memset(&props, 0, sizeof(props));
    props.device_index = device_index;
    props.sm_major = (uint32_t)major;
    props.sm_minor = (uint32_t)minor;
    props.arch_variant = arch_var;
    props.sm_count = (sm_count > 0) ? (uint32_t)sm_count : 0u;
    props.unified_memory = (integrated != 0) ? 1u : 0u;
    props.p2p_same_host = p2p_ok;
    props.graphs_supported = (drv->cuGraphInstantiateWithFlags != NULL && drv->cuGraphLaunch != NULL) ? 1u : 0u;
    props.vram_bytes = (uint64_t)total_mem;
    props.l2_bytes = (l2_size > 0) ? (uint64_t)l2_size : 0u;
    props.device_name = name_buf;

    return lmf_cuda_fill_device_caps(&props, out_dev);
}
