/*
 * rk_cuda_loader.h — Strictly opt-in runtime dlopen("libcuda.so.1") Driver API loader.
 *
 * Properties:
 *   - Zero compile-time dependency on the CUDA SDK (<cuda.h> is not required).
 *   - Cleanly reports RK_ERR_UNSUPPORTED on CPU-only machines without libcuda.so.1.
 *   - Resolves core memory, launch, stream, and CUDA Graph driver entrypoints once at init.
 */
#ifndef RK_CUDA_LOADER_H
#define RK_CUDA_LOADER_H

#include "recipe_core.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef int32_t  RkCuResult;
typedef int32_t  RkCuDevice;
typedef uint64_t RkCuDevicePtr;
typedef void    *RkCuContext;
typedef void    *RkCuStream;
typedef void    *RkCuFunction;
typedef void    *RkCuGraph;
typedef void    *RkCuGraphExec;

#define RK_CU_SUCCESS 0

/* Standard CUDA Driver device attribute ordinals (ABI-stable across driver releases). */
enum RkCuDeviceAttr {
    RK_CU_ATTR_MULTIPROCESSOR_COUNT    = 16,
    RK_CU_ATTR_INTEGRATED              = 18,
    RK_CU_ATTR_L2_CACHE_SIZE           = 38,
    RK_CU_ATTR_COMPUTE_CAP_MAJOR       = 75,
    RK_CU_ATTR_COMPUTE_CAP_MINOR       = 76,
    RK_CU_ATTR_CONCURRENT_MANAGED      = 89
};

typedef RkCuResult (*RkCuInitFn)(uint32_t flags);
typedef RkCuResult (*RkCuDriverGetVersionFn)(int32_t *driver_version);
typedef RkCuResult (*RkCuDeviceGetCountFn)(int32_t *count);
typedef RkCuResult (*RkCuDeviceGetFn)(RkCuDevice *device, int32_t ordinal);
typedef RkCuResult (*RkCuDeviceGetNameFn)(char *name, int32_t len, RkCuDevice dev);
typedef RkCuResult (*RkCuDeviceGetAttributeFn)(int32_t *pi, int32_t attrib, RkCuDevice dev);
typedef RkCuResult (*RkCuDeviceTotalMemFn)(size_t *bytes, RkCuDevice dev);
typedef RkCuResult (*RkCuDeviceCanAccessPeerFn)(int32_t *can_access, RkCuDevice dev, RkCuDevice peer);
typedef RkCuResult (*RkCuCtxSetCurrentFn)(RkCuContext ctx);
typedef RkCuResult (*RkCuMemAllocFn)(RkCuDevicePtr *dptr, size_t bytesize);
typedef RkCuResult (*RkCuMemFreeFn)(RkCuDevicePtr dptr);
typedef RkCuResult (*RkCuMemHostAllocFn)(void **pp, size_t bytesize, uint32_t flags);
typedef RkCuResult (*RkCuMemFreeHostFn)(void *p);
typedef RkCuResult (*RkCuMemHostRegisterFn)(void *p, size_t bytesize, uint32_t flags);
typedef RkCuResult (*RkCuMemHostUnregisterFn)(void *p);
typedef RkCuResult (*RkCuMemcpyHtoDAsyncFn)(RkCuDevicePtr dst, const void *src, size_t bytes, RkCuStream stream);
typedef RkCuResult (*RkCuMemcpyDtoHAsyncFn)(void *dst, RkCuDevicePtr src, size_t bytes, RkCuStream stream);
typedef RkCuResult (*RkCuStreamSynchronizeFn)(RkCuStream stream);
typedef RkCuResult (*RkCuLaunchKernelFn)(
    RkCuFunction f,
    uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
    uint32_t block_x, uint32_t block_y, uint32_t block_z,
    uint32_t shared_mem_bytes, RkCuStream stream,
    void **kernel_params, void **extra
);
typedef RkCuResult (*RkCuLaunchKernelExFn)(const void *config, RkCuFunction f, void **kernel_params, void **extra);
typedef RkCuResult (*RkCuStreamBeginCaptureFn)(RkCuStream stream, uint32_t mode);
typedef RkCuResult (*RkCuStreamEndCaptureFn)(RkCuStream stream, RkCuGraph *graph);
typedef RkCuResult (*RkCuGraphInstantiateWithFlagsFn)(RkCuGraphExec *exec, RkCuGraph graph, uint64_t flags);
typedef RkCuResult (*RkCuGraphLaunchFn)(RkCuGraphExec exec, RkCuStream stream);
typedef RkCuResult (*RkCuGraphExecDestroyFn)(RkCuGraphExec exec);
typedef RkCuResult (*RkCuGraphDestroyFn)(RkCuGraph graph);

typedef struct RkCudaDriver {
    void                           *dl_handle;
    int32_t                         driver_version;
    uint32_t                        loaded;
    RkCuInitFn                      cuInit;
    RkCuDriverGetVersionFn          cuDriverGetVersion;
    RkCuDeviceGetCountFn            cuDeviceGetCount;
    RkCuDeviceGetFn                 cuDeviceGet;
    RkCuDeviceGetNameFn             cuDeviceGetName;
    RkCuDeviceGetAttributeFn        cuDeviceGetAttribute;
    RkCuDeviceTotalMemFn            cuDeviceTotalMem;
    RkCuDeviceCanAccessPeerFn       cuDeviceCanAccessPeer;
    RkCuCtxSetCurrentFn             cuCtxSetCurrent;
    RkCuMemAllocFn                  cuMemAlloc;
    RkCuMemFreeFn                   cuMemFree;
    RkCuMemHostAllocFn              cuMemHostAlloc;
    RkCuMemFreeHostFn               cuMemFreeHost;
    RkCuMemHostRegisterFn           cuMemHostRegister;
    RkCuMemHostUnregisterFn         cuMemHostUnregister;
    RkCuMemcpyHtoDAsyncFn           cuMemcpyHtoDAsync;
    RkCuMemcpyDtoHAsyncFn           cuMemcpyDtoHAsync;
    RkCuStreamSynchronizeFn         cuStreamSynchronize;
    RkCuLaunchKernelFn              cuLaunchKernel;
    RkCuLaunchKernelExFn            cuLaunchKernelEx; /* optional, NULL on older drivers */
    RkCuStreamBeginCaptureFn        cuStreamBeginCapture;
    RkCuStreamEndCaptureFn          cuStreamEndCapture;
    RkCuGraphInstantiateWithFlagsFn cuGraphInstantiateWithFlags;
    RkCuGraphLaunchFn               cuGraphLaunch;
    RkCuGraphExecDestroyFn          cuGraphExecDestroy;
    RkCuGraphDestroyFn              cuGraphDestroy;
} RkCudaDriver;

/* Load libcuda.so.1 (or a caller-supplied library path for diagnostics/tests). */
RkStatus rk_cuda_loader_open(RkCudaDriver *out_drv, char *opt_err, size_t err_cap);
RkStatus rk_cuda_loader_open_path(
    const char *lib_path,
    RkCudaDriver *out_drv,
    char *opt_err,
    size_t err_cap
);
void rk_cuda_loader_close(RkCudaDriver *drv);

/* Probe RkIsaCaps and RkDeviceCaps for `device_index` using a loaded driver. */
RkStatus rk_cuda_loader_probe_device(
    const RkCudaDriver *drv,
    uint32_t device_index,
    RkIsaCaps *out_isa,
    RkDeviceCaps *out_dev,
    char *opt_err,
    size_t err_cap
);

#ifdef __cplusplus
}
#endif

#endif /* RK_CUDA_LOADER_H */
