//! Automated C11-vs-Rust ABI layout, offset, and constant parity test (P2-2).
//!
//! Compiles a C11 probe against `include/lmframe_core.h` and checks every struct size,
//! field offset, and constant against BOTH `crates/rk-abi` and `templates/rust/src/abi.rs`.

use core::mem::{offset_of, size_of};
use rk_abi::*;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

/// Stub opaque core type so `templates/rust/src/abi.rs` compiles directly inside this test crate.
#[repr(C)]
pub struct LmfCore {
    _opaque: [u8; 0],
}

#[path = "../../../templates/rust/src/abi.rs"]
mod template_abi;

fn run_c11_probe(body: &str) -> BTreeMap<String, String> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let include_dir = manifest_dir.join("../../include");
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let work_dir =
        std::env::temp_dir().join(format!("rk_abi_parity_{}_{nanos}", std::process::id()));
    std::fs::create_dir_all(&work_dir).expect("create temp dir");
    let src_path = work_dir.join("probe.c");
    let bin_path = work_dir.join("probe");

    let c_src = format!(
        "#include <stddef.h>\n#include <stdint.h>\n#include <stdio.h>\n#include \"lmframe_core.h\"\n\
         #define P_SZ(T) printf(\"size.%s=%zu\\n\", #T, sizeof(T))\n\
         #define P_OFF(T, F) printf(\"off.%s.%s=%zu\\n\", #T, #F, offsetof(T, F))\n\
         #define P_I64(C) printf(\"const.%s=%lld\\n\", #C, (long long)(C))\n\
         #define P_U64(C) printf(\"const.%s=%llu\\n\", #C, (unsigned long long)(C))\n\
         int main(void) {{\n{body}return 0;\n}}\n"
    );
    std::fs::write(&src_path, c_src).expect("write probe.c");

    let cc = std::env::var("CC").unwrap_or_else(|_| "cc".to_string());
    let compile = Command::new(&cc)
        .args(["-std=c11", "-Wall", "-Wextra", "-Werror", "-I"])
        .arg(&include_dir)
        .arg(&src_path)
        .arg("-o")
        .arg(&bin_path)
        .output()
        .expect("invoke C11 compiler");
    assert!(
        compile.status.success(),
        "C11 parity probe failed to compile:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&compile.stdout),
        String::from_utf8_lossy(&compile.stderr),
    );

    let run = Command::new(&bin_path).output().expect("run C11 probe");
    let _ = std::fs::remove_dir_all(&work_dir);
    assert!(run.status.success(), "C11 probe exited non-zero");

    let stdout = String::from_utf8(run.stdout).expect("utf-8 probe output");
    let mut map = BTreeMap::new();
    for line in stdout.lines() {
        let (k, v) = line.split_once('=').expect("key=value line");
        map.insert(k.to_string(), v.to_string());
    }
    map
}

macro_rules! parity_suite {
    (
        both_structs { $( $bt:ident { $( $bf:ident ),+ $(,)? } ),+ $(,)? }
        rk_only_structs { $( $rt:ident { $( $rf:ident ),+ $(,)? } ),+ $(,)? }
        i64_consts { $( $ic:ident ),+ $(,)? }
        u64_consts { $( $uc:ident ),+ $(,)? }
    ) => {{
        let mut probe_body = String::new();
        $(
            let _ = writeln!(probe_body, "P_SZ({});", stringify!($bt));
            $( let _ = writeln!(probe_body, "P_OFF({}, {});", stringify!($bt), stringify!($bf)); )+
        )+
        $(
            let _ = writeln!(probe_body, "P_SZ({});", stringify!($rt));
            $( let _ = writeln!(probe_body, "P_OFF({}, {});", stringify!($rt), stringify!($rf)); )+
        )+
        $( let _ = writeln!(probe_body, "P_I64({});", stringify!($ic)); )+
        $( let _ = writeln!(probe_body, "P_U64({});", stringify!($uc)); )+

        let c = run_c11_probe(&probe_body);

        $(
            let expected_sz: usize = c[concat!("size.", stringify!($bt))].parse().unwrap();
            assert_eq!(size_of::<$bt>(), expected_sz, "rk_abi sizeof({})", stringify!($bt));
            assert_eq!(
                size_of::<template_abi::$bt>(),
                expected_sz,
                "templates/rust/src/abi.rs sizeof({})",
                stringify!($bt)
            );
            $(
                let expected_off: usize =
                    c[concat!("off.", stringify!($bt), ".", stringify!($bf))].parse().unwrap();
                assert_eq!(
                    offset_of!($bt, $bf),
                    expected_off,
                    "rk_abi offsetof({}, {})",
                    stringify!($bt),
                    stringify!($bf)
                );
                assert_eq!(
                    offset_of!(template_abi::$bt, $bf),
                    expected_off,
                    "templates/rust/src/abi.rs offsetof({}, {})",
                    stringify!($bt),
                    stringify!($bf)
                );
            )+
        )+

        $(
            let expected_sz: usize = c[concat!("size.", stringify!($rt))].parse().unwrap();
            assert_eq!(size_of::<$rt>(), expected_sz, "rk_abi sizeof({})", stringify!($rt));
            $(
                let expected_off: usize =
                    c[concat!("off.", stringify!($rt), ".", stringify!($rf))].parse().unwrap();
                assert_eq!(
                    offset_of!($rt, $rf),
                    expected_off,
                    "rk_abi offsetof({}, {})",
                    stringify!($rt),
                    stringify!($rf)
                );
            )+
        )+

        $(
            let expected = c[concat!("const.", stringify!($ic))].as_str();
            assert_eq!($ic.to_string(), expected, "rk_abi const {}", stringify!($ic));
            assert_eq!(
                template_abi::$ic.to_string(),
                expected,
                "templates/rust/src/abi.rs const {}",
                stringify!($ic)
            );
        )+
        $(
            let expected = c[concat!("const.", stringify!($uc))].as_str();
            assert_eq!($uc.to_string(), expected, "rk_abi const {}", stringify!($uc));
            assert_eq!(
                template_abi::$uc.to_string(),
                expected,
                "templates/rust/src/abi.rs const {}",
                stringify!($uc)
            );
        )+
    }};
}

#[test]
fn c11_header_matches_rk_abi_and_rust_template_abi_byte_for_byte() {
    parity_suite! {
        both_structs {
            LmfIsaCaps {
                struct_size, abi_version, backend_kind, arch_id, arch_variant, wave_size,
                feature_flags,
            },
            LmfDeviceCaps {
                device_index, sm_or_cu_count, os_major, os_minor, vram_bytes, uma_carveout_bytes,
                l2_bytes, mem_bw_gbps_x10, runtime_flags, device_name,
            },
            LmfTopologyConfig {
                tp_size, world_size, comm_transport, kv_group_mode, kv_group_start, kv_group_count,
                rendezvous_port, rendezvous_addr, comm_ext,
            },
            LmfModelDesc {
                execution_kind, weight_format, vocab_size, max_seq_len, kv_page_tokens,
                max_batch_slots, max_draft_width, vision_placement, state_flags, core_cap_flags,
                weights_bytes, kv_pool_bytes, recurrent_pool_bytes, scratch_arena_bytes, model_id,
            },
            LmfCoreCreateParams {
                device_index, max_batch_slots, max_seq_len, flags, topology, core_options_json,
            },
            LmfWeightLoadParams { flags, model_dir, aux_dir, spill_dir },
            LmfSlotStats {
                active_slots, free_slots, kv_pages_used, kv_pages_total, spilled_slots,
            },
            LmfStepInput {
                mode, flags, num_slots, total_tokens, top_k, slot_ids, pos_offsets, row_counts,
                token_ids, vision_span_counts, vision_spans,
            },
            LmfStepOutput {
                out_tokens_cap, out_topk_rows_cap, out_tokens, out_accepted_counts, out_top_ids,
                out_top_logits, out_row_lse,
            },
            LmfPhaseSample { phase_id, launches, duration_ns, name },
            LmfStepTelemetry {
                graphs_replayed, total_launches, kv_pages_used, phases_cap, phases_written,
                core_host_ns, gpu_step_ns, phases,
            },
            LmfCoreVtableV1 {
                struct_size, abi_version, probe_caps, core_create, core_load_weights,
                core_describe, core_capabilities_json, core_destroy, core_last_error, slot_alloc,
                slot_free, slot_reset, slot_clone_cow, slot_snapshot, slot_commit_batch,
                slot_rollback, slot_spill, slot_restore, slot_stats, step, draft_load,
                draft_destroy, draft_reset_slot, draft_clone_slot, draft_absorb, draft_propose,
                vision_encode, vision_span_free,
            },
        }
        rk_only_structs {
            LmfDraftLoadParams { max_draft_width, flags, drafter_dir },
            LmfDrafterDesc { max_draft_width, step1_width, est_draft_us, drafter_flags },
            LmfDraftProposeInput {
                num_slots, flags, slot_ids, pos_offsets, anchor_tokens, target_widths,
            },
            LmfDraftProposeOutput {
                out_tokens_cap, out_draft_tokens, out_widths, out_confidences,
            },
            LmfVisionInput {
                dtype, width, height, channels, insert_token_pos, data_bytes, data,
            },
        }
        i64_consts {
            LMF_OK, LMF_ERR_INVALID_ARG, LMF_ERR_ABI_MISMATCH, LMF_ERR_OUT_OF_MEMORY,
            LMF_ERR_NO_FREE_SLOTS, LMF_ERR_INVALID_SLOT, LMF_ERR_UNSUPPORTED, LMF_ERR_IO,
            LMF_ERR_BACKEND, LMF_ERR_WEIGHTS, LMF_ERR_STATE_NOT_REPLAYABLE,
            LMF_ERR_BUFFER_TOO_SMALL, LMF_ERR_INTERNAL,
        }
        u64_consts {
            LMF_ABI_VERSION_MAJOR, LMF_ABI_VERSION_MINOR, LMF_ABI_VERSION, LMF_INVALID_SLOT_ID,
            LMF_BACKEND_CPU_MOCK, LMF_BACKEND_CUDA, LMF_BACKEND_HIP, LMF_BACKEND_METAL,
            LMF_ISA_FEAT_FP16_MMA, LMF_ISA_FEAT_BF16_MMA, LMF_ISA_FEAT_FP8_MMA,
            LMF_ISA_FEAT_MXFP8, LMF_ISA_FEAT_FP4_MMA, LMF_ISA_FEAT_INT8_WMMA,
            LMF_ISA_FEAT_TCGEN05, LMF_ISA_FEAT_WMMA11, LMF_ISA_FEAT_WMMA12, LMF_ISA_FEAT_PDL,
            LMF_ISA_FEAT_METAL_TENSOR_UNIT, LMF_ISA_FEAT_ASYNC_COPY, LMF_ISA_FEAT_WGMMA,
            LMF_DEV_FLAG_UNIFIED_MEMORY, LMF_DEV_FLAG_P2P_SAME_HOST,
            LMF_DEV_FLAG_METAL4_QUEUES, LMF_DEV_FLAG_ANE_AVAILABLE,
            LMF_DEV_FLAG_TENSOR_LAYOUT_VERIFIED, LMF_DEV_FLAG_GRAPHS_SUPPORTED,
            LMF_DEV_FLAG_NVME_DIRECT,
            LMF_COMM_NONE, LMF_COMM_PCIE_P2P, LMF_COMM_NVLINK, LMF_COMM_IPC, LMF_COMM_ROCE,
            LMF_COMM_ROCE_MULTI, LMF_COMM_ROCE_RELAY,
            LMF_KV_GROUP_EVEN_SHARD, LMF_KV_GROUP_REPLICATED, LMF_KV_GROUP_UNEVEN_SPLIT,
            LMF_EXEC_CAUSAL_LM, LMF_EXEC_MULTIMODAL_LM, LMF_EXEC_DIFFUSION,
            LMF_EXEC_AUDIO_ENCODER, LMF_EXEC_TTS_CODEC, LMF_EXEC_DECISION_HEAD,
            LMF_FMT_UNKNOWN, LMF_FMT_BF16, LMF_FMT_FP16, LMF_FMT_FP8_BLOCK128, LMF_FMT_MXFP8,
            LMF_FMT_NVFP4, LMF_FMT_EXL3, LMF_FMT_AWQ, LMF_FMT_GGML, LMF_FMT_MIXED, LMF_FMT_CUSTOM,
            LMF_VISION_NONE, LMF_VISION_REPLICATED, LMF_VISION_STAGE0, LMF_VISION_LAST_RANK,
            LMF_VISION_HOST_STAGED,
            LMF_STATE_PAGED_KV, LMF_STATE_RECURRENT_SSM, LMF_STATE_RECURRENT_REPLAY,
            LMF_STATE_MLA_LATENT, LMF_STATE_CONV_RING, LMF_STATE_PLE_CONV,
            LMF_STATE_LOOPED_STEPS,
            LMF_CORE_CAP_SLOT_COW, LMF_CORE_CAP_SLOT_SPILL, LMF_CORE_CAP_IN_MODEL_MTP,
            LMF_CORE_CAP_EXT_DRAFTER, LMF_CORE_CAP_VISION_ENCODE, LMF_CORE_CAP_LOGITS_TOPK,
            LMF_CORE_CAP_BATCHED_PREFILL, LMF_CORE_CAP_DETERMINISTIC,
            LMF_STEP_PREFILL, LMF_STEP_DECODE, LMF_STEP_VERIFY_REPLAY,
            LMF_STEP_FLAG_DETERMINISTIC, LMF_STEP_FLAG_USE_MTP, LMF_STEP_FLAG_RETURN_TOPK,
            LMF_STEP_FLAG_CAPTURE_PHASE, LMF_STEP_FLAG_ALL_ROW_LOGITS,
            LMF_STEP_FLAG_PREFILL_NO_LOGITS,
            LMF_DRAFTER_FLAG_REQUIRES_PREFILL_ABSORB, LMF_DRAFTER_FLAG_SUPPORTS_CLONE_SLOT,
            LMF_DRAFTER_FLAG_EMITS_CONFIDENCES,
            LMF_DTYPE_U8, LMF_DTYPE_FP16, LMF_DTYPE_BF16, LMF_DTYPE_FP32,
        }
    }
}
