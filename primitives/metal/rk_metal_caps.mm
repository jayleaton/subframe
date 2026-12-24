/*
 * rk_metal_caps.mm — Optional macOS Objective-C++ runtime Metal probe.
 *
 * Strictly guarded by __APPLE__ && __OBJC__ so non-Apple toolchains ignore it
 * cleanly while Apple Silicon builds reuse the pure C11 mapper in rk_metal_caps.h.
 */
#if defined(__APPLE__) && defined(__OBJC__)

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "rk_metal_caps.h"

extern "C" RkStatus rk_metal_probe_default_device(
    uint32_t tensor_layout_verified,
    RkIsaCaps *out_isa,
    RkDeviceCaps *out_dev
) {
    if (out_isa == NULL || out_dev == NULL) {
        return RK_ERR_INVALID_ARG;
    }

    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device == nil) {
            return RK_ERR_UNSUPPORTED;
        }

        uint32_t family = RK_METAL_FAMILY_APPLE7;
#ifdef MTLGPUFamilyApple10
        if ([device supportsFamily:MTLGPUFamilyApple10]) {
            family = RK_METAL_FAMILY_APPLE10;
        } else
#endif
        if ([device supportsFamily:MTLGPUFamilyApple9]) {
            family = RK_METAL_FAMILY_APPLE9;
        } else if ([device supportsFamily:MTLGPUFamilyApple8]) {
            family = RK_METAL_FAMILY_APPLE8;
        } else if ([device supportsFamily:MTLGPUFamilyApple7]) {
            family = RK_METAL_FAMILY_APPLE7;
        } else {
            return RK_ERR_UNSUPPORTED;
        }

        RkStatus st = rk_metal_fill_isa_caps(family, 0u, out_isa);
        if (st != RK_OK) {
            return st;
        }

        NSProcessInfo *proc = [NSProcessInfo processInfo];
        NSOperatingSystemVersion os_ver = [proc operatingSystemVersion];
        const char *dev_name = [[device name] UTF8String];

        RkMetalRawDeviceProps props;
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

        return rk_metal_fill_device_caps(&props, out_dev);
    }
}

#endif /* defined(__APPLE__) && defined(__OBJC__) */
