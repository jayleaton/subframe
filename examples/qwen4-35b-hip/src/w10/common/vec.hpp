// SPDX-License-Identifier: Apache-2.0
//
// Copyright 2026 TensorFold contributors
// Source: https://github.com/ashhart/TensorFold (commit c05d9ff3b879b94d2c7c0d35967b5b1536eeb7e0)
// Upstream path: zig/kernels/hip/common/vec.hpp
//
// Licensed under the Apache License, Version 2.0 (see repository LICENSE and NOTICE).
// Unmodified from upstream apart from this provenance header.

#pragma once

// The 128-bit vector the tiles load code words and activation rows with.

namespace tf {
namespace rocm {

using u32x4 = unsigned __attribute__((ext_vector_type(4)));

}  // namespace rocm
}  // namespace tf
