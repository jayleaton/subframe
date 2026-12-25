//! Zero-allocation proof (custom GlobalAlloc) and <5 us FFI dispatch microbench.

use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use core::sync::atomic::{AtomicUsize, Ordering};
use rk_abi::{
    CoreCreateConfig, CoreHandle, CoreLibrary, LMF_STEP_DECODE, LMF_STEP_FLAG_RETURN_TOPK,
    LMF_STEP_PREFILL, LMF_STEP_VERIFY_REPLAY, StepInputView, StepOutputView, WeightLoadConfig,
};
use std::alloc::System;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

struct CountingAlloc;

thread_local! {
    static COUNTING_ARMED: Cell<bool> = const { Cell::new(false) };
}

static ARMED_ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

// SAFETY: Delegates directly to `std::alloc::System` while counting armed allocations.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING_ARMED.with(Cell::get) {
            ARMED_ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Forwarding to system allocator with identical layout.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Forwarding to system allocator with identical pointer and layout.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNTING_ARMED.with(Cell::get) {
            ARMED_ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Forwarding to system allocator with identical args.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<F: FnOnce()>(f: F) -> usize {
    ARMED_ALLOC_COUNT.store(0, Ordering::SeqCst);
    COUNTING_ARMED.with(|c| c.set(true));
    f();
    COUNTING_ARMED.with(|c| c.set(false));
    ARMED_ALLOC_COUNT.load(Ordering::SeqCst)
}

fn locate_mock_cdylib() -> PathBuf {
    let exe = std::env::current_exe().expect("current_exe");
    let deps_dir = exe.parent().expect("target/<profile>/deps directory");
    let target_dir = deps_dir.parent().expect("target/<profile> directory");
    let lib_name = if cfg!(target_os = "macos") {
        "librk_mock_core.dylib"
    } else if cfg!(target_os = "windows") {
        "rk_mock_core.dll"
    } else {
        "librk_mock_core.so"
    };
    let in_deps = deps_dir.join(lib_name);
    if in_deps.exists() {
        return in_deps;
    }
    target_dir.join(lib_name)
}

fn setup_core(lib: Arc<CoreLibrary>) -> (CoreHandle, u32, u32) {
    let mut core = CoreHandle::create(
        lib,
        &CoreCreateConfig {
            device_index: 0,
            max_batch_slots: 8,
            max_seq_len: 2048,
            ..Default::default()
        },
    )
    .expect("core_create");
    core.load_weights(&WeightLoadConfig {
        model_dir: "mock/weights".to_string(),
        ..Default::default()
    })
    .expect("load_weights");
    let slot = core.slot_alloc().expect("slot_alloc");
    let mut first_tok = [0u32; 1];
    core.step(
        &StepInputView {
            mode: LMF_STEP_PREFILL,
            flags: 0,
            top_k: 0,
            slot_ids: &[slot],
            pos_offsets: &[0],
            row_counts: &[4],
            token_ids: &[1, 2, 3, 4],
            vision_span_counts: None,
            vision_spans: None,
        },
        &mut StepOutputView {
            out_tokens: Some(&mut first_tok),
            out_accepted_counts: None,
            out_top_ids: None,
            out_top_logits: None,
            out_row_lse: None,
            out_topk_rows_cap: 0,
        },
        None,
    )
    .expect("prefill");
    (core, slot, first_tok[0])
}

#[test]
fn steady_state_hot_path_performs_zero_heap_allocations() {
    let lib = CoreLibrary::from_static_vtable(rk_mock_core::vtable()).expect("static");
    let (mut core, slot, mut tok) = setup_core(lib);
    let mut drafter = core.load_drafter("mock/drafter", 7, 0).expect("drafter");
    drafter.absorb(&[slot], &[4]).expect("initial absorb");

    let mut pos = 4u32;
    let mut out_tok = [0u32; 1];
    let mut top_ids = [0u32; 8];
    let mut top_logits = [0.0f32; 8];
    let mut row_lse = [0.0f32; 1];

    // 1. Steady-state step(DECODE) x 200 -> 0 allocations
    let decode_allocs = measure_allocs(|| {
        for _ in 0..200 {
            core.step(
                &StepInputView {
                    mode: LMF_STEP_DECODE,
                    flags: 0,
                    top_k: 0,
                    slot_ids: &[slot],
                    pos_offsets: &[pos],
                    row_counts: &[1],
                    token_ids: &[tok],
                    vision_span_counts: None,
                    vision_spans: None,
                },
                &mut StepOutputView {
                    out_tokens: Some(&mut out_tok),
                    out_accepted_counts: None,
                    out_top_ids: None,
                    out_top_logits: None,
                    out_row_lse: None,
                    out_topk_rows_cap: 0,
                },
                None,
            )
            .expect("decode");
            tok = out_tok[0];
            pos += 1;
        }
    });
    assert_eq!(
        decode_allocs, 0,
        "step(DECODE) allocated {decode_allocs} times"
    );

    // 2. Steady-state step(DECODE | RETURN_TOPK) x 50 -> 0 allocations
    let topk_allocs = measure_allocs(|| {
        for _ in 0..50 {
            core.step(
                &StepInputView {
                    mode: LMF_STEP_DECODE,
                    flags: LMF_STEP_FLAG_RETURN_TOPK,
                    top_k: 8,
                    slot_ids: &[slot],
                    pos_offsets: &[pos],
                    row_counts: &[1],
                    token_ids: &[tok],
                    vision_span_counts: None,
                    vision_spans: None,
                },
                &mut StepOutputView {
                    out_tokens: Some(&mut out_tok),
                    out_accepted_counts: None,
                    out_top_ids: Some(&mut top_ids),
                    out_top_logits: Some(&mut top_logits),
                    out_row_lse: Some(&mut row_lse),
                    out_topk_rows_cap: 1,
                },
                None,
            )
            .expect("decode topk");
            tok = out_tok[0];
            pos += 1;
        }
    });
    assert_eq!(
        topk_allocs, 0,
        "step(DECODE|RETURN_TOPK) allocated {topk_allocs} times"
    );

    // 3. Steady-state draft_propose + step(VERIFY_REPLAY) + slot_commit_batch + draft_absorb x 100 -> 0 allocations
    let mut draft_toks = [0u32; 7];
    let mut draft_w = [0u32; 1];
    let mut draft_conf = [0.0f32; 7];
    let mut verify_in = [0u32; 8];
    let mut verify_out = [0u32; 8];

    let verify_allocs = measure_allocs(|| {
        for iter in 0..100 {
            drafter
                .propose(
                    &[slot],
                    &[pos],
                    &[tok],
                    &[7],
                    0,
                    &mut draft_toks,
                    &mut draft_w,
                    Some(&mut draft_conf),
                )
                .expect("propose");
            let k = draft_w[0] as usize;
            verify_in[0] = tok;
            verify_in[1..=k].copy_from_slice(&draft_toks[..k]);
            core.step(
                &StepInputView {
                    mode: LMF_STEP_VERIFY_REPLAY,
                    flags: 0,
                    top_k: 0,
                    slot_ids: &[slot],
                    pos_offsets: &[pos],
                    row_counts: &[(k + 1) as u32],
                    token_ids: &verify_in[..=k],
                    vision_span_counts: None,
                    vision_spans: None,
                },
                &mut StepOutputView {
                    out_tokens: Some(&mut verify_out[..=k]),
                    out_accepted_counts: None,
                    out_top_ids: None,
                    out_top_logits: None,
                    out_row_lse: None,
                    out_topk_rows_cap: 0,
                },
                None,
            )
            .expect("verify");

            if iter % 10 == 0 {
                core.slot_commit_batch(&[slot], &[0]).expect("rollback");
            } else {
                core.slot_commit_batch(&[slot], &[2]).expect("commit 2");
                drafter.absorb(&[slot], &[2]).expect("absorb");
                tok = verify_out[1];
                pos += 2;
            }
        }
    });
    assert_eq!(
        verify_allocs, 0,
        "VERIFY_REPLAY + slot_commit_batch + drafter allocated {verify_allocs} times"
    );
    eprintln!(
        "ZERO_ALLOC_RECEIPT: decode_allocs={decode_allocs} topk_allocs={topk_allocs} verify_commit_draft_allocs={verify_allocs}"
    );
}

fn bench_ffi_latency(label: &str, lib: Arc<CoreLibrary>) {
    let (mut core, slot, mut tok) = setup_core(lib);
    let mut pos = 4u32;
    let mut out_tok = [0u32; 1];

    // Warmup
    for _ in 0..500 {
        if pos >= 1900 {
            core.slot_reset(slot).expect("reset");
            pos = 0;
        }
        core.step(
            &StepInputView {
                mode: LMF_STEP_DECODE,
                flags: 0,
                top_k: 0,
                slot_ids: &[slot],
                pos_offsets: &[pos],
                row_counts: &[1],
                token_ids: &[tok],
                vision_span_counts: None,
                vision_spans: None,
            },
            &mut StepOutputView {
                out_tokens: Some(&mut out_tok),
                out_accepted_counts: None,
                out_top_ids: None,
                out_top_logits: None,
                out_row_lse: None,
                out_topk_rows_cap: 0,
            },
            None,
        )
        .expect("warmup");
        tok = out_tok[0];
        pos += 1;
    }

    const SAMPLES: usize = 5_000;
    let mut latencies_ns = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        if pos >= 1900 {
            core.slot_reset(slot).expect("reset");
            pos = 0;
        }
        let t0 = Instant::now();
        core.step(
            &StepInputView {
                mode: LMF_STEP_DECODE,
                flags: 0,
                top_k: 0,
                slot_ids: &[slot],
                pos_offsets: &[pos],
                row_counts: &[1],
                token_ids: &[tok],
                vision_span_counts: None,
                vision_spans: None,
            },
            &mut StepOutputView {
                out_tokens: Some(&mut out_tok),
                out_accepted_counts: None,
                out_top_ids: None,
                out_top_logits: None,
                out_row_lse: None,
                out_topk_rows_cap: 0,
            },
            None,
        )
        .expect("bench step");
        latencies_ns.push(t0.elapsed().as_nanos() as u64);
        tok = out_tok[0];
        pos += 1;
    }

    latencies_ns.sort_unstable();
    let p50 = latencies_ns[SAMPLES / 2];
    let p95 = latencies_ns[(SAMPLES * 95) / 100];
    let p99 = latencies_ns[(SAMPLES * 99) / 100];
    eprintln!("FFI_BENCH_RECEIPT [{label}]: samples={SAMPLES} p50={p50}ns p95={p95}ns p99={p99}ns");
    assert!(
        p99 < 5_000,
        "[{label}] FFI dispatch p99 {p99}ns exceeded 5000ns (5 us) budget"
    );
}

#[test]
fn ffi_dispatch_overhead_is_under_5_microseconds() {
    let static_lib = CoreLibrary::from_static_vtable(rk_mock_core::vtable()).expect("static");
    bench_ffi_latency("static", static_lib);

    let cdylib_path = locate_mock_cdylib();
    // SAFETY: Loading the freshly built `rk-mock-core` cdylib from Cargo's target dir.
    let dyn_lib = unsafe { CoreLibrary::load_dynamic(&cdylib_path) }.expect("dlopen");
    bench_ffi_latency("dlopen", dyn_lib);
}
