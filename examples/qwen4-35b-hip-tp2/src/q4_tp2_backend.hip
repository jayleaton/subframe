/*
 * q4_tp2_backend.hip — TP=2 HIP Model Core Backend wrapper overriding q4_hip_forward.hpp
 * with TP=2-specialized collectives, fused AR+HC, Sequence-Parallel prefill HC, and verify MoE.
 */
#include "q4_tp2_forward.hpp"
#define Q4_HIP_FORWARD_HPP
#include "../../qwen4-35b-hip/src/q4_hip_backend.hip"
