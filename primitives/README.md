# Strictly Opt-In Runtime and Kernel Primitives

This directory holds optional, backend-specific runtime and kernel building blocks (CUDA, HIP, Metal, CPU) that model cores may opt into.

Rules:
- Primitives are strictly opt-in: a model core may bypass any primitive in favor of a specialized kernel with zero penalty.
- Zero hot-path abstraction tax across the `rk-abi` boundary.
- Keep model-specific shapes and weights out of shared primitives.
