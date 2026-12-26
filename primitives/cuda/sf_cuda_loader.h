/*
 * sf_cuda_loader.h — Strictly opt-in runtime dlopen("libcuda.so.1") Driver API loader.
 *
 * Properties:
 *   - Zero compile-time dependency on the CUDA SDK (<cuda.h> is not required).
 *   - Cleanly reports SF_ERR_UNSUPPORTED on CPU-only machines without libcuda.so.1.
 *   - Resolves core memory, launch, stream, and CUDA Graph driver entrypoints once at init.
 */
#ifndef SF_CUDA_LOADER_H
#define SF_CUDA_LOADER_H

#include "subframe_core.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef int32_t  SfCuResult;
typedef int32_t  SfCuDevice;
typedef uint64_t SfCuDevicePtr;
typedef void    *SfCuContext;
typedef void    *SfCuStream;
typedef void    *SfCuFunction;
typedef void    *SfCuGraph;
typedef void    *SfCuGraphExec;

#define SF_CU_SUCCESS 0

/* Standard CUDA Driver device attribute ordinals (ABI-stable across driver releases). */
enum SfCuDeviceAttr {
    SF_CU_ATTR_MULTIPROCESSOR_COUNT    = 16,
    SF_CU_ATTR_INTEGRATED              = 18,
    SF_CU_ATTR_L2_CACHE_SIZE           = 38,
    SF_CU_ATTR_COMPUTE_CAP_MAJOR       = 75,
    SF_CU_ATTR_COMPUTE_CAP_MINOR       = 76,
    SF_CU_ATTR_CONCURRENT_MANAGED      = 89
};

typedef SfCuResult (*SfCuInitFn)(uint32_t flags);
typedef SfCuResult (*SfCuDriverGetVersionFn)(int32_t *driver_version);
typedef SfCuResult (*SfCuDeviceGetCountFn)(int32_t *count);
typedef SfCuResult (*SfCuDeviceGetFn)(SfCuDevice *device, int32_t ordinal);
typedef SfCuResult (*SfCuDeviceGetNameFn)(char *name, int32_t len, SfCuDevice dev);
typedef SfCuResult (*SfCuDeviceGetAttributeFn)(int32_t *pi, int32_t attrib, SfCuDevice dev);
typedef SfCuResult (*SfCuDeviceTotalMemFn)(size_t *bytes, SfCuDevice dev);
typedef SfCuResult (*SfCuDeviceCanAccessPeerFn)(int32_t *can_access, SfCuDevice dev, SfCuDevice peer);
typedef SfCuResult (*SfCuCtxSetCurrentFn)(SfCuContext ctx);
typedef SfCuResult (*SfCuMemAllocFn)(SfCuDevicePtr *dptr, size_t bytesize);
typedef SfCuResult (*SfCuMemFreeFn)(SfCuDevicePtr dptr);
typedef SfCuResult (*SfCuMemHostAllocFn)(void **pp, size_t bytesize, uint32_t flags);
typedef SfCuResult (*SfCuMemFreeHostFn)(void *p);
typedef SfCuResult (*SfCuMemHostRegisterFn)(void *p, size_t bytesize, uint32_t flags);
typedef SfCuResult (*SfCuMemHostUnregisterFn)(void *p);
typedef SfCuResult (*SfCuMemcpyHtoDAsyncFn)(SfCuDevicePtr dst, const void *src, size_t bytes, SfCuStream stream);
typedef SfCuResult (*SfCuMemcpyDtoHAsyncFn)(void *dst, SfCuDevicePtr src, size_t bytes, SfCuStream stream);
typedef SfCuResult (*SfCuStreamSynchronizeFn)(SfCuStream stream);
typedef SfCuResult (*SfCuLaunchKernelFn)(
    SfCuFunction f,
    uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
    uint32_t block_x, uint32_t block_y, uint32_t block_z,
    uint32_t shared_mem_bytes, SfCuStream stream,
    void **kernel_params, void **extra
);
typedef SfCuResult (*SfCuLaunchKernelExFn)(const void *config, SfCuFunction f, void **kernel_params, void **extra);
typedef SfCuResult (*SfCuStreamBeginCaptureFn)(SfCuStream stream, uint32_t mode);
typedef SfCuResult (*SfCuStreamEndCaptureFn)(SfCuStream stream, SfCuGraph *graph);
typedef SfCuResult (*SfCuGraphInstantiateWithFlagsFn)(SfCuGraphExec *exec, SfCuGraph graph, uint64_t flags);
typedef SfCuResult (*SfCuGraphLaunchFn)(SfCuGraphExec exec, SfCuStream stream);
typedef SfCuResult (*SfCuGraphExecDestroyFn)(SfCuGraphExec exec);
typedef SfCuResult (*SfCuGraphDestroyFn)(SfCuGraph graph);

typedef struct SfCudaDriver {
    void                           *dl_handle;
    int32_t                         driver_version;
    uint32_t                        loaded;
    SfCuInitFn                      cuInit;
    SfCuDriverGetVersionFn          cuDriverGetVersion;
    SfCuDeviceGetCountFn            cuDeviceGetCount;
    SfCuDeviceGetFn                 cuDeviceGet;
    SfCuDeviceGetNameFn             cuDeviceGetName;
    SfCuDeviceGetAttributeFn        cuDeviceGetAttribute;
    SfCuDeviceTotalMemFn            cuDeviceTotalMem;
    SfCuDeviceCanAccessPeerFn       cuDeviceCanAccessPeer;
    SfCuCtxSetCurrentFn             cuCtxSetCurrent;
    SfCuMemAllocFn                  cuMemAlloc;
    SfCuMemFreeFn                   cuMemFree;
    SfCuMemHostAllocFn              cuMemHostAlloc;
    SfCuMemFreeHostFn               cuMemFreeHost;
    SfCuMemHostRegisterFn           cuMemHostRegister;
    SfCuMemHostUnregisterFn         cuMemHostUnregister;
    SfCuMemcpyHtoDAsyncFn           cuMemcpyHtoDAsync;
    SfCuMemcpyDtoHAsyncFn           cuMemcpyDtoHAsync;
    SfCuStreamSynchronizeFn         cuStreamSynchronize;
    SfCuLaunchKernelFn              cuLaunchKernel;
    SfCuLaunchKernelExFn            cuLaunchKernelEx; /* optional, NULL on older drivers */
    SfCuStreamBeginCaptureFn        cuStreamBeginCapture;
    SfCuStreamEndCaptureFn          cuStreamEndCapture;
    SfCuGraphInstantiateWithFlagsFn cuGraphInstantiateWithFlags;
    SfCuGraphLaunchFn               cuGraphLaunch;
    SfCuGraphExecDestroyFn          cuGraphExecDestroy;
    SfCuGraphDestroyFn              cuGraphDestroy;
} SfCudaDriver;

/* Load libcuda.so.1 (or a caller-supplied library path for diagnostics/tests). */
SfStatus sf_cuda_loader_open(SfCudaDriver *out_drv, char *opt_err, size_t err_cap);
SfStatus sf_cuda_loader_open_path(
    const char *lib_path,
    SfCudaDriver *out_drv,
    char *opt_err,
    size_t err_cap
);
void sf_cuda_loader_close(SfCudaDriver *drv);

/* Probe SfIsaCaps and SfDeviceCaps for `device_index` using a loaded driver. */
SfStatus sf_cuda_loader_probe_device(
    const SfCudaDriver *drv,
    uint32_t device_index,
    SfIsaCaps *out_isa,
    SfDeviceCaps *out_dev,
    char *opt_err,
    size_t err_cap
);

#ifdef __cplusplus
}
#endif

#endif /* SF_CUDA_LOADER_H */
