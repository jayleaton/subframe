//! Engine-thread-exclusive (`!Send + !Sync`) `CoreHandle` with zero-alloc hot paths.

use crate::config::{
    CoreCreateConfig, CoreMetadata, WeightLoadConfig, validate_core_metadata,
    validate_descriptor_header,
};
use crate::consts::{
    SF_ABI_VERSION, SF_ERR_BUFFER_TOO_SMALL, SF_INVALID_SLOT_ID, SF_OK, SfCore, SfDrafter,
    SfStatus, SfVisionSpan,
};
use crate::error::{AbiError, StatusCode};
use crate::ext_handles::{DrafterHandle, VisionSpanHandle};
use crate::loader::{CoreLibrary, c_error_ptr_to_string};
use crate::types::{
    SfCoreCreateParams, SfDraftLoadParams, SfDrafterDesc, SfModelDesc, SfSlotStats,
    SfTopologyConfig, SfVisionInput, SfWeightLoadParams,
};
use core::ffi::{c_char, c_void};
use core::mem::size_of;
use core::ptr::{self, NonNull};
use std::ffi::CString;
use std::rc::Rc;
use std::sync::Arc;

pub(crate) struct CoreInner {
    pub(crate) raw: NonNull<SfCore>,
    pub(crate) library: Arc<CoreLibrary>,
}

impl CoreInner {
    pub(crate) fn last_error(&self) -> String {
        let Some(f) = self.library.vtable().core_last_error else {
            return String::new();
        };
        // SAFETY: `self.raw` is a live `SfCore*` owned by `CoreInner`.
        let msg = c_error_ptr_to_string(unsafe { f(self.raw.as_ptr()) });
        if msg.is_empty() {
            // SAFETY: ABI defines `core_last_error(NULL)` as thread-local error fallback.
            return c_error_ptr_to_string(unsafe { f(ptr::null()) });
        }
        msg
    }

    #[inline]
    pub(crate) fn check(&self, status: SfStatus) -> Result<(), AbiError> {
        if status == SF_OK {
            return Ok(());
        }
        Err(AbiError::Status {
            code: StatusCode::from_raw(status),
            message: self.last_error(),
        })
    }
}

impl Drop for CoreInner {
    fn drop(&mut self) {
        if let Some(destroy) = self.library.vtable().core_destroy {
            // SAFETY: `CoreInner` drops only after all child `DrafterHandle`/`VisionSpanHandle`s.
            unsafe { destroy(self.raw.as_ptr()) };
        }
    }
}

/// Engine-thread-exclusive (`!Send`, `!Sync`) RAII handle to a loaded model core.
pub struct CoreHandle {
    pub(crate) inner: Rc<CoreInner>,
    device_index: u32,
}

impl CoreHandle {
    /// Create a new core instance on the calling engine thread.
    pub fn create(library: Arc<CoreLibrary>, cfg: &CoreCreateConfig) -> Result<Self, AbiError> {
        cfg.validate()?;
        let create_fn = library
            .vtable()
            .core_create
            .ok_or(AbiError::MissingRequiredFn("core_create"))?;

        let c_opts = opt_cstring(cfg.core_options_json.as_deref(), "core_options_json")?;
        let c_rendezvous = cfg
            .topology
            .as_ref()
            .and_then(|t| t.rendezvous_addr.as_deref())
            .map(|s| CString::new(s).map_err(|_| AbiError::InteriorNul("rendezvous_addr")))
            .transpose()?;

        let raw_topo = cfg.topology.as_ref().map(|t| SfTopologyConfig {
            struct_size: size_of::<SfTopologyConfig>() as u32,
            abi_version: SF_ABI_VERSION,
            tp_size: t.tp_size,
            pp_size: t.pp_size,
            ep_size: t.ep_size,
            tp_rank: t.tp_rank,
            pp_rank: t.pp_rank,
            ep_rank: t.ep_rank,
            world_size: t.world_size,
            global_rank: t.global_rank,
            comm_transport: t.comm_transport,
            kv_group_mode: t.kv_group_mode,
            kv_group_start: t.kv_group_start,
            kv_group_count: t.kv_group_count,
            rendezvous_port: t.rendezvous_port,
            _pad0: 0,
            rendezvous_addr: c_rendezvous.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
            comm_ext: ptr::null(),
        });

        let params = SfCoreCreateParams {
            struct_size: size_of::<SfCoreCreateParams>() as u32,
            abi_version: SF_ABI_VERSION,
            device_index: cfg.device_index,
            max_batch_slots: cfg.max_batch_slots,
            max_seq_len: cfg.max_seq_len,
            flags: cfg.flags,
            topology: raw_topo.as_ref().map_or(ptr::null(), ptr::from_ref),
            core_options_json: c_opts.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
        };

        let mut raw_core: *mut SfCore = ptr::null_mut();
        // SAFETY: All pointers in `params` stay valid for the duration of `core_create`.
        let status = unsafe { create_fn(&params, &mut raw_core) };
        if status != SF_OK {
            return Err(AbiError::Status {
                code: StatusCode::from_raw(status),
                message: library.last_thread_error(),
            });
        }
        let raw = NonNull::new(raw_core).ok_or(AbiError::NullOutputPointer("out_core"))?;
        Ok(Self {
            inner: Rc::new(CoreInner { raw, library }),
            device_index: cfg.device_index,
        })
    }

    #[must_use]
    pub fn library(&self) -> &Arc<CoreLibrary> {
        &self.inner.library
    }

    #[must_use]
    pub fn last_error(&self) -> String {
        self.inner.last_error()
    }

    pub fn load_weights(&mut self, cfg: &WeightLoadConfig) -> Result<(), AbiError> {
        cfg.validate()?;
        let load_fn = self
            .inner
            .library
            .vtable()
            .core_load_weights
            .ok_or(AbiError::MissingRequiredFn("core_load_weights"))?;
        let c_model =
            CString::new(cfg.model_dir.as_str()).map_err(|_| AbiError::InteriorNul("model_dir"))?;
        let c_aux = opt_cstring(cfg.aux_dir.as_deref(), "aux_dir")?;
        let c_spill = opt_cstring(cfg.spill_dir.as_deref(), "spill_dir")?;
        let params = SfWeightLoadParams {
            struct_size: size_of::<SfWeightLoadParams>() as u32,
            abi_version: SF_ABI_VERSION,
            flags: cfg.flags,
            _pad0: 0,
            model_dir: c_model.as_ptr(),
            aux_dir: c_aux.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
            spill_dir: c_spill.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
        };
        // SAFETY: `self.inner.raw` and all CString pointers in `params` are valid.
        let status = unsafe { load_fn(self.inner.raw.as_ptr(), &params) };
        self.inner.check(status)
    }

    pub fn describe(&self) -> Result<SfModelDesc, AbiError> {
        let f = self
            .inner
            .library
            .vtable()
            .core_describe
            .ok_or(AbiError::MissingRequiredFn("core_describe"))?;
        let mut desc = SfModelDesc::default();
        // SAFETY: `desc` is initialized with `struct_size` and `abi_version`.
        let status = unsafe { f(self.inner.raw.as_ptr(), &mut desc) };
        self.inner.check(status)?;
        validate_descriptor_header(
            "SfModelDesc",
            desc.struct_size,
            size_of::<SfModelDesc>(),
            desc.abi_version,
        )?;
        Ok(desc)
    }

    pub fn capabilities_json(&self) -> Result<String, AbiError> {
        let f = self
            .inner
            .library
            .vtable()
            .core_capabilities_json
            .ok_or(AbiError::MissingRequiredFn("core_capabilities_json"))?;
        let mut buf = vec![0u8; 4096];
        let mut out_len: usize = 0;
        // SAFETY: `buf` is writable for `buf.len()` bytes.
        let mut status = unsafe {
            f(
                self.inner.raw.as_ptr(),
                buf.as_mut_ptr().cast::<c_char>(),
                buf.len(),
                &mut out_len,
            )
        };
        if status == SF_ERR_BUFFER_TOO_SMALL {
            let required = out_len.checked_add(1).ok_or(AbiError::InvalidDescriptor {
                descriptor: "core_capabilities_json",
                reason: "reported length overflowed usize".to_string(),
            })?;
            if required > buf.len() {
                buf.resize(required, 0);
                out_len = 0;
                // SAFETY: `buf` was resized to hold `out_len` bytes plus the NUL terminator.
                status = unsafe {
                    f(
                        self.inner.raw.as_ptr(),
                        buf.as_mut_ptr().cast::<c_char>(),
                        buf.len(),
                        &mut out_len,
                    )
                };
            }
        }
        self.inner.check(status)?;
        if out_len >= buf.len() {
            return Err(AbiError::InvalidDescriptor {
                descriptor: "core_capabilities_json",
                reason: format!(
                    "returned out_len ({out_len}) leaves no room for NUL terminator in buffer of {} bytes",
                    buf.len()
                ),
            });
        }
        let end = buf[..out_len]
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(out_len);
        Ok(String::from_utf8_lossy(&buf[..end]).into_owned())
    }

    /// Snapshot and validate immutable startup metadata (`SfIsaCaps`, `SfDeviceCaps`,
    /// `SfModelDesc`, optional `SfCoreLimitsV1`, capabilities JSON, and shell-authoritative
    /// `ValidatedCoreFeatures`).
    pub fn snapshot_metadata(&self) -> Result<CoreMetadata, AbiError> {
        let (isa, device) = self.inner.library.probe_caps(self.device_index)?;
        let model = self.describe()?;
        let mut features = validate_core_metadata(&self.inner.library, &isa, &device, &model)?;
        if let Some(limits) = self.query_limits()? {
            features.max_verify_tokens =
                (limits.max_verify_tokens > 0).then_some(limits.max_verify_tokens);
            features.max_logit_rows = (limits.max_logit_rows > 0).then_some(limits.max_logit_rows);
            features.max_prefill_tokens =
                (limits.max_prefill_tokens > 0).then_some(limits.max_prefill_tokens);
        }
        let capabilities_json = self.capabilities_json()?;
        Ok(CoreMetadata {
            isa,
            device,
            model,
            capabilities_json,
            features,
        })
    }

    #[inline]
    pub fn slot_alloc(&mut self) -> Result<u32, AbiError> {
        let f = self
            .inner
            .library
            .vtable()
            .slot_alloc
            .ok_or(AbiError::MissingRequiredFn("slot_alloc"))?;
        let mut slot_id = SF_INVALID_SLOT_ID;
        // SAFETY: `self.inner.raw` and `slot_id` are valid.
        let status = unsafe { f(self.inner.raw.as_ptr(), &mut slot_id) };
        self.inner.check(status)?;
        Ok(slot_id)
    }

    #[inline]
    pub fn slot_free(&mut self, slot_id: u32) -> Result<(), AbiError> {
        let f = self
            .inner
            .library
            .vtable()
            .slot_free
            .ok_or(AbiError::MissingRequiredFn("slot_free"))?;
        // SAFETY: `self.inner.raw` is valid.
        self.inner
            .check(unsafe { f(self.inner.raw.as_ptr(), slot_id) })
    }

    #[inline]
    pub fn slot_reset(&mut self, slot_id: u32) -> Result<(), AbiError> {
        let f = self
            .inner
            .library
            .vtable()
            .slot_reset
            .ok_or(AbiError::MissingRequiredFn("slot_reset"))?;
        // SAFETY: `self.inner.raw` is valid.
        self.inner
            .check(unsafe { f(self.inner.raw.as_ptr(), slot_id) })
    }

    #[inline]
    pub fn slot_clone_cow(
        &mut self,
        src_slot_id: u32,
        prefix_tokens: u32,
    ) -> Result<u32, AbiError> {
        let f = self
            .inner
            .library
            .vtable()
            .slot_clone_cow
            .ok_or(AbiError::MissingRequiredFn("slot_clone_cow"))?;
        let mut dst = SF_INVALID_SLOT_ID;
        // SAFETY: `self.inner.raw` and `dst` are valid.
        let status = unsafe {
            f(
                self.inner.raw.as_ptr(),
                src_slot_id,
                prefix_tokens,
                &mut dst,
            )
        };
        self.inner.check(status)?;
        Ok(dst)
    }

    #[inline]
    pub fn slot_snapshot(&mut self, slot_id: u32) -> Result<(), AbiError> {
        let f = self
            .inner
            .library
            .vtable()
            .slot_snapshot
            .ok_or(AbiError::MissingRequiredFn("slot_snapshot"))?;
        // SAFETY: `self.inner.raw` is valid.
        self.inner
            .check(unsafe { f(self.inner.raw.as_ptr(), slot_id) })
    }

    #[inline]
    pub fn slot_commit_batch(
        &mut self,
        slot_ids: &[u32],
        accepted_tokens: &[u32],
    ) -> Result<(), AbiError> {
        if slot_ids.len() != accepted_tokens.len() {
            return Err(AbiError::InvalidArgument(
                "slot_ids and accepted_tokens length mismatch",
            ));
        }
        let num_slots = u32::try_from(slot_ids.len())
            .map_err(|_| AbiError::InvalidArgument("num_slots exceeds u32::MAX"))?;
        let f = self
            .inner
            .library
            .vtable()
            .slot_commit_batch
            .ok_or(AbiError::MissingRequiredFn("slot_commit_batch"))?;
        // SAFETY: Both slices have length `num_slots`.
        let status = unsafe {
            f(
                self.inner.raw.as_ptr(),
                slot_ids.as_ptr(),
                accepted_tokens.as_ptr(),
                num_slots,
            )
        };
        self.inner.check(status)
    }

    #[inline]
    pub fn slot_rollback(&mut self, slot_id: u32) -> Result<(), AbiError> {
        let f = self
            .inner
            .library
            .vtable()
            .slot_rollback
            .ok_or(AbiError::MissingRequiredFn("slot_rollback"))?;
        // SAFETY: `self.inner.raw` is valid.
        self.inner
            .check(unsafe { f(self.inner.raw.as_ptr(), slot_id) })
    }

    #[inline]
    pub fn slot_spill(&mut self, slot_id: u32) -> Result<(), AbiError> {
        let f = self
            .inner
            .library
            .vtable()
            .slot_spill
            .ok_or(AbiError::MissingRequiredFn("slot_spill"))?;
        // SAFETY: `self.inner.raw` is valid.
        self.inner
            .check(unsafe { f(self.inner.raw.as_ptr(), slot_id) })
    }

    #[inline]
    pub fn slot_restore(&mut self, slot_id: u32) -> Result<(), AbiError> {
        let f = self
            .inner
            .library
            .vtable()
            .slot_restore
            .ok_or(AbiError::MissingRequiredFn("slot_restore"))?;
        // SAFETY: `self.inner.raw` is valid.
        self.inner
            .check(unsafe { f(self.inner.raw.as_ptr(), slot_id) })
    }

    #[inline]
    pub fn slot_stats(&self) -> Result<SfSlotStats, AbiError> {
        let f = self
            .inner
            .library
            .vtable()
            .slot_stats
            .ok_or(AbiError::MissingRequiredFn("slot_stats"))?;
        let mut stats = SfSlotStats::default();
        // SAFETY: `stats` is initialized with `struct_size` and `abi_version`.
        let status = unsafe { f(self.inner.raw.as_ptr(), &mut stats) };
        self.inner.check(status)?;
        validate_descriptor_header(
            "SfSlotStats",
            stats.struct_size,
            size_of::<SfSlotStats>(),
            stats.abi_version,
        )?;
        Ok(stats)
    }

    /// Load an optional external speculative drafter attached to this core.
    pub fn load_drafter(
        &mut self,
        drafter_dir: &str,
        max_draft_width: u32,
        flags: u32,
    ) -> Result<DrafterHandle, AbiError> {
        let f = self
            .inner
            .library
            .vtable()
            .draft_load
            .ok_or(AbiError::Unsupported("draft_load"))?;
        let c_dir = CString::new(drafter_dir).map_err(|_| AbiError::InteriorNul("drafter_dir"))?;
        let params = SfDraftLoadParams {
            struct_size: size_of::<SfDraftLoadParams>() as u32,
            abi_version: SF_ABI_VERSION,
            max_draft_width,
            flags,
            drafter_dir: c_dir.as_ptr(),
        };
        let mut raw_drafter: *mut SfDrafter = ptr::null_mut();
        let mut desc = SfDrafterDesc::default();
        // SAFETY: All pointers remain valid for `draft_load`.
        let status = unsafe {
            f(
                self.inner.raw.as_ptr(),
                &params,
                &mut raw_drafter,
                &mut desc,
            )
        };
        self.inner.check(status)?;
        let raw = NonNull::new(raw_drafter).ok_or(AbiError::NullOutputPointer("out_drafter"))?;
        let handle = DrafterHandle {
            raw,
            core: Rc::clone(&self.inner),
            desc,
        };
        validate_descriptor_header(
            "SfDrafterDesc",
            desc.struct_size,
            size_of::<SfDrafterDesc>(),
            desc.abi_version,
        )?;
        Ok(handle)
    }

    /// Pre-encode a multimodal vision span attached to this core.
    pub fn vision_encode(
        &mut self,
        dtype: u32,
        width: u32,
        height: u32,
        channels: u32,
        insert_token_pos: u32,
        data: &[u8],
    ) -> Result<VisionSpanHandle, AbiError> {
        let f = self
            .inner
            .library
            .vtable()
            .vision_encode
            .ok_or(AbiError::Unsupported("vision_encode"))?;
        let input = SfVisionInput {
            struct_size: size_of::<SfVisionInput>() as u32,
            abi_version: SF_ABI_VERSION,
            dtype,
            width,
            height,
            channels,
            insert_token_pos,
            _pad0: 0,
            data_bytes: data.len() as u64,
            data: data.as_ptr().cast::<c_void>(),
        };
        let mut raw_span: *mut SfVisionSpan = ptr::null_mut();
        // SAFETY: `input.data` points to `data` for `data.len()` bytes.
        let status = unsafe { f(self.inner.raw.as_ptr(), &input, &mut raw_span) };
        self.inner.check(status)?;
        let raw = NonNull::new(raw_span).ok_or(AbiError::NullOutputPointer("out_span"))?;
        Ok(VisionSpanHandle {
            raw,
            core: Rc::clone(&self.inner),
        })
    }
}

fn opt_cstring(value: Option<&str>, field: &'static str) -> Result<Option<CString>, AbiError> {
    value
        .map(|s| CString::new(s).map_err(|_| AbiError::InteriorNul(field)))
        .transpose()
}
