/*
 * lmf_cuda_loader.h — Strictly opt-in runtime dlopen("libcuda.so.1") Driver API loader.
 *
 * Properties:
 *   - Zero compile-time dependency on the CUDA SDK (<cuda.h> is not required).
 *   - Cleanly reports LMF_ERR_UNSUPPORTED on CPU-only machines without libcuda.so.1.
 *   - Resolves core memory, launch, stream, and CUDA Graph driver entrypoints once at init.
 */
#ifndef LMF_CUDA_LOADER_H
#define LMF_CUDA_LOADER_H

#include "lmframe_core.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef int32_t  LmfCuResult;
typedef int32_t  LmfCuDevice;
typedef uint64_t LmfCuDevicePtr;
typedef void    *LmfCuContext;
typedef void    *LmfCuStream;
typedef void    *LmfCuFunction;
typedef void    *LmfCuGraph;
typedef void    *LmfCuGraphExec;

#define LMF_CU_SUCCESS 0

/* Standard CUDA Driver device attribute ordinals (ABI-stable across driver releases). */
enum LmfCuDeviceAttr {
    LMF_CU_ATTR_MULTIPROCESSOR_COUNT    = 16,
    LMF_CU_ATTR_INTEGRATED              = 18,
    LMF_CU_ATTR_L2_CACHE_SIZE           = 38,
    LMF_CU_ATTR_COMPUTE_CAP_MAJOR       = 75,
    LMF_CU_ATTR_COMPUTE_CAP_MINOR       = 76,
    LMF_CU_ATTR_CONCURRENT_MANAGED      = 89
};

typedef LmfCuResult (*LmfCuInitFn)(uint32_t flags);
typedef LmfCuResult (*LmfCuDriverGetVersionFn)(int32_t *driver_version);
typedef LmfCuResult (*LmfCuDeviceGetCountFn)(int32_t *count);
typedef LmfCuResult (*LmfCuDeviceGetFn)(LmfCuDevice *device, int32_t ordinal);
typedef LmfCuResult (*LmfCuDeviceGetNameFn)(char *name, int32_t len, LmfCuDevice dev);
typedef LmfCuResult (*LmfCuDeviceGetAttributeFn)(int32_t *pi, int32_t attrib, LmfCuDevice dev);
typedef LmfCuResult (*LmfCuDeviceTotalMemFn)(size_t *bytes, LmfCuDevice dev);
typedef LmfCuResult (*LmfCuDeviceCanAccessPeerFn)(int32_t *can_access, LmfCuDevice dev, LmfCuDevice peer);
typedef LmfCuResult (*LmfCuCtxSetCurrentFn)(LmfCuContext ctx);
typedef LmfCuResult (*LmfCuMemAllocFn)(LmfCuDevicePtr *dptr, size_t bytesize);
typedef LmfCuResult (*LmfCuMemFreeFn)(LmfCuDevicePtr dptr);
typedef LmfCuResult (*LmfCuMemHostAllocFn)(void **pp, size_t bytesize, uint32_t flags);
typedef LmfCuResult (*LmfCuMemFreeHostFn)(void *p);
typedef LmfCuResult (*LmfCuMemHostRegisterFn)(void *p, size_t bytesize, uint32_t flags);
typedef LmfCuResult (*LmfCuMemHostUnregisterFn)(void *p);
typedef LmfCuResult (*LmfCuMemcpyHtoDAsyncFn)(LmfCuDevicePtr dst, const void *src, size_t bytes, LmfCuStream stream);
typedef LmfCuResult (*LmfCuMemcpyDtoHAsyncFn)(void *dst, LmfCuDevicePtr src, size_t bytes, LmfCuStream stream);
typedef LmfCuResult (*LmfCuStreamSynchronizeFn)(LmfCuStream stream);
typedef LmfCuResult (*LmfCuLaunchKernelFn)(
    LmfCuFunction f,
    uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
    uint32_t block_x, uint32_t block_y, uint32_t block_z,
    uint32_t shared_mem_bytes, LmfCuStream stream,
    void **kernel_params, void **extra
);
typedef LmfCuResult (*LmfCuLaunchKernelExFn)(const void *config, LmfCuFunction f, void **kernel_params, void **extra);
typedef LmfCuResult (*LmfCuStreamBeginCaptureFn)(LmfCuStream stream, uint32_t mode);
typedef LmfCuResult (*LmfCuStreamEndCaptureFn)(LmfCuStream stream, LmfCuGraph *graph);
typedef LmfCuResult (*LmfCuGraphInstantiateWithFlagsFn)(LmfCuGraphExec *exec, LmfCuGraph graph, uint64_t flags);
typedef LmfCuResult (*LmfCuGraphLaunchFn)(LmfCuGraphExec exec, LmfCuStream stream);
typedef LmfCuResult (*LmfCuGraphExecDestroyFn)(LmfCuGraphExec exec);
typedef LmfCuResult (*LmfCuGraphDestroyFn)(LmfCuGraph graph);

typedef struct LmfCudaDriver {
    void                           *dl_handle;
    int32_t                         driver_version;
    uint32_t                        loaded;
    LmfCuInitFn                      cuInit;
    LmfCuDriverGetVersionFn          cuDriverGetVersion;
    LmfCuDeviceGetCountFn            cuDeviceGetCount;
    LmfCuDeviceGetFn                 cuDeviceGet;
    LmfCuDeviceGetNameFn             cuDeviceGetName;
    LmfCuDeviceGetAttributeFn        cuDeviceGetAttribute;
    LmfCuDeviceTotalMemFn            cuDeviceTotalMem;
    LmfCuDeviceCanAccessPeerFn       cuDeviceCanAccessPeer;
    LmfCuCtxSetCurrentFn             cuCtxSetCurrent;
    LmfCuMemAllocFn                  cuMemAlloc;
    LmfCuMemFreeFn                   cuMemFree;
    LmfCuMemHostAllocFn              cuMemHostAlloc;
    LmfCuMemFreeHostFn               cuMemFreeHost;
    LmfCuMemHostRegisterFn           cuMemHostRegister;
    LmfCuMemHostUnregisterFn         cuMemHostUnregister;
    LmfCuMemcpyHtoDAsyncFn           cuMemcpyHtoDAsync;
    LmfCuMemcpyDtoHAsyncFn           cuMemcpyDtoHAsync;
    LmfCuStreamSynchronizeFn         cuStreamSynchronize;
    LmfCuLaunchKernelFn              cuLaunchKernel;
    LmfCuLaunchKernelExFn            cuLaunchKernelEx; /* optional, NULL on older drivers */
    LmfCuStreamBeginCaptureFn        cuStreamBeginCapture;
    LmfCuStreamEndCaptureFn          cuStreamEndCapture;
    LmfCuGraphInstantiateWithFlagsFn cuGraphInstantiateWithFlags;
    LmfCuGraphLaunchFn               cuGraphLaunch;
    LmfCuGraphExecDestroyFn          cuGraphExecDestroy;
    LmfCuGraphDestroyFn              cuGraphDestroy;
} LmfCudaDriver;

/* Load libcuda.so.1 (or a caller-supplied library path for diagnostics/tests). */
LmfStatus lmf_cuda_loader_open(LmfCudaDriver *out_drv, char *opt_err, size_t err_cap);
LmfStatus lmf_cuda_loader_open_path(
    const char *lib_path,
    LmfCudaDriver *out_drv,
    char *opt_err,
    size_t err_cap
);
void lmf_cuda_loader_close(LmfCudaDriver *drv);

/* Probe LmfIsaCaps and LmfDeviceCaps for `device_index` using a loaded driver. */
LmfStatus lmf_cuda_loader_probe_device(
    const LmfCudaDriver *drv,
    uint32_t device_index,
    LmfIsaCaps *out_isa,
    LmfDeviceCaps *out_dev,
    char *opt_err,
    size_t err_cap
);

#ifdef __cplusplus
}
#endif

#endif /* LMF_CUDA_LOADER_H */
