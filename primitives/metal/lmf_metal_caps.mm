/*
 * lmf_metal_caps.mm — Optional macOS Objective-C++ runtime Metal probe.
 *
 * Strictly guarded by __APPLE__ && __OBJC__ so non-Apple toolchains ignore it
 * cleanly while Apple Silicon builds reuse the pure C11 mapper in lmf_metal_caps.h.
 */
#if defined(__APPLE__) && defined(__OBJC__)

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "lmf_metal_caps.h"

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

        uint32_t family = LMF_METAL_FAMILY_APPLE7;
#ifdef MTLGPUFamilyApple10
        if ([device supportsFamily:MTLGPUFamilyApple10]) {
            family = LMF_METAL_FAMILY_APPLE10;
        } else
#endif
        if ([device supportsFamily:MTLGPUFamilyApple9]) {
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
