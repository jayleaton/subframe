/*
 * lmf_metal_caps.mm — Optional macOS Objective-C++ runtime Metal probe.
 *
 * Strictly guarded by __APPLE__ && __OBJC__ so non-Apple toolchains ignore it
 * cleanly while Apple Silicon builds reuse the pure C11 mapper in lmf_metal_caps.h.
 */
#if defined(__APPLE__) && defined(__OBJC__)

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <dlfcn.h>

#include "lmf_metal_caps.h"

namespace {

/*
 * Probe Apple Silicon GPU core count from IORegistry (`gpu-core-count`) via
 * runtime dlopen of IOKit so callers only need `-framework Metal -framework Foundation`.
 */
uint32_t lmf_metal_probe_gpu_core_count(id<MTLDevice> device) {
    void *iokit = dlopen("/System/Library/Frameworks/IOKit.framework/IOKit", RTLD_LAZY | RTLD_LOCAL);
    if (iokit == NULL) {
        return 0u;
    }

    typedef uint32_t (*io_get_matching_fn)(uint32_t, CFMutableDictionaryRef);
    typedef CFMutableDictionaryRef (*io_id_matching_fn)(uint64_t);
    typedef CFMutableDictionaryRef (*io_service_matching_fn)(const char *);
    typedef CFTypeRef (*io_create_prop_fn)(uint32_t, CFStringRef, CFAllocatorRef, uint32_t);
    typedef int32_t (*io_object_release_fn)(uint32_t);

    auto fn_get = reinterpret_cast<io_get_matching_fn>(
        dlsym(iokit, "IOServiceGetMatchingService")
    );
    auto fn_id_match = reinterpret_cast<io_id_matching_fn>(
        dlsym(iokit, "IORegistryEntryIDMatching")
    );
    auto fn_svc_match = reinterpret_cast<io_service_matching_fn>(
        dlsym(iokit, "IOServiceMatching")
    );
    auto fn_prop = reinterpret_cast<io_create_prop_fn>(
        dlsym(iokit, "IORegistryEntryCreateCFProperty")
    );
    auto fn_release = reinterpret_cast<io_object_release_fn>(
        dlsym(iokit, "IOObjectRelease")
    );

    uint32_t cores = 0u;
    if (fn_get != NULL && fn_prop != NULL && fn_release != NULL) {
        uint32_t service = 0u;
        if (fn_id_match != NULL && [device respondsToSelector:@selector(registryID)]) {
            CFMutableDictionaryRef match = fn_id_match([device registryID]);
            if (match != NULL) {
                service = fn_get(0u, match);
            }
        }
        if (service == 0u && fn_svc_match != NULL) {
            CFMutableDictionaryRef match = fn_svc_match("AGXAccelerator");
            if (match != NULL) {
                service = fn_get(0u, match);
            }
        }
        if (service == 0u && fn_svc_match != NULL) {
            CFMutableDictionaryRef match = fn_svc_match("IOAccelerator");
            if (match != NULL) {
                service = fn_get(0u, match);
            }
        }
        if (service != 0u) {
            CFTypeRef prop = fn_prop(service, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0u);
            if (prop != NULL) {
                if (CFGetTypeID(prop) == CFNumberGetTypeID()) {
                    int32_t val = 0;
                    if (CFNumberGetValue(static_cast<CFNumberRef>(prop), kCFNumberSInt32Type, &val)
                        && val > 0) {
                        cores = static_cast<uint32_t>(val);
                    }
                }
                CFRelease(prop);
            }
            fn_release(service);
        }
    }

    dlclose(iokit);
    return cores;
}

} // namespace

extern "C" LmfStatus lmf_metal_probe_default_device(
    uint32_t tensor_layout_verified,
    LmfIsaCaps *out_isa,
    LmfDeviceCaps *out_dev
) {
    if (out_isa == NULL || out_dev == NULL) {
        return LMF_ERR_INVALID_ARG;
    }

    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device == nil) {
            return LMF_ERR_UNSUPPORTED;
        }

        /*
         * MTLGPUFamily is an NS_ENUM (not a preprocessor macro), so `#ifdef MTLGPUFamilyApple10`
         * is always false. Use the SDK symbol on macOS 26+ SDKs and its stable enum value (1010)
         * on older SDKs; supportsFamily: returns NO safely when unrecognized on older runtimes.
         */
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && (__MAC_OS_X_VERSION_MAX_ALLOWED >= 260000)
        const MTLGPUFamily apple10_family = MTLGPUFamilyApple10;
#else
        const MTLGPUFamily apple10_family = static_cast<MTLGPUFamily>(1010);
#endif

        uint32_t family = LMF_METAL_FAMILY_APPLE7;
        if ([device supportsFamily:apple10_family]) {
            family = LMF_METAL_FAMILY_APPLE10;
        } else if ([device supportsFamily:MTLGPUFamilyApple9]) {
            family = LMF_METAL_FAMILY_APPLE9;
        } else if ([device supportsFamily:MTLGPUFamilyApple8]) {
            family = LMF_METAL_FAMILY_APPLE8;
        } else if ([device supportsFamily:MTLGPUFamilyApple7]) {
            family = LMF_METAL_FAMILY_APPLE7;
        } else {
            return LMF_ERR_UNSUPPORTED;
        }

        LmfStatus st = lmf_metal_fill_isa_caps(family, 0u, out_isa);
        if (st != LMF_OK) {
            return st;
        }

        NSProcessInfo *proc = [NSProcessInfo processInfo];
        NSOperatingSystemVersion os_ver = [proc operatingSystemVersion];
        const char *dev_name = [[device name] UTF8String];

        LmfMetalRawDeviceProps props;
        memset(&props, 0, sizeof(props));
        props.device_index = 0u;
        props.apple_family = family;
        props.gpu_core_count = lmf_metal_probe_gpu_core_count(device);
        props.os_major = (uint32_t)os_ver.majorVersion;
        props.os_minor = (uint32_t)os_ver.minorVersion;
        props.metal4_queues = (os_ver.majorVersion >= 26) ? 1u : 0u;
        props.ane_available = 1u;
        props.tensor_layout_verified = (tensor_layout_verified != 0u) ? 1u : 0u;
        props.recommended_max_working_set = (uint64_t)[device recommendedMaxWorkingSetSize];
        props.total_system_ram_bytes = (uint64_t)[proc physicalMemory];
        props.device_name = dev_name;

        return lmf_metal_fill_device_caps(&props, out_dev);
    }
}

#endif /* defined(__APPLE__) && defined(__OBJC__) */
