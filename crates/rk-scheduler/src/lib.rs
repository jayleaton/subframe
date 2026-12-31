//! Continuous batch scheduler, speculative decoding controller, deterministic host sampler,
//! and dedicated `!Sync` engine thread driving `rk_abi::CoreHandle`.

pub mod api;
mod copy_index;
mod core_cluster;
mod dist_coordinator;
mod dist_coordinator_ext;
mod dist_follower;
mod dist_follower_ops;
mod dist_proto;
mod dist_rendezvous;
pub mod engine;
mod engine_loop;
mod engine_reload;
pub mod health;
pub mod policy;
pub mod sampler;
pub mod scheduler;
mod scheduler_admit;
mod scheduler_prefill;
mod scheduler_steps;
mod scheduler_teacher_force;
mod scheduler_verify;
pub mod scratch;
mod slot;
pub mod spec;
mod verify_bucket;
mod verify_budget;

pub use api::{
    CompletedGeneration, DEFAULT_BURST_COALESCE_MS, DEFAULT_PREFILL_CHUNK_COLD,
    DEFAULT_PREFILL_CHUNK_MIXED, DEFAULT_SAMPLING_TOP_K, DrafterLoadConfig, EngineConfig,
    EngineError, EventNotifier, FinishReason, MAX_TEACHER_FORCE_ENTRIES, ReloadConfig, RequestId,
    RequestStream, SamplingParams, SchedulerConfig, SpecMode, SubmitRequest, TeacherForceMode,
    TeacherForceRequest, TeacherForceResponse, TokenEvent, VisionPayload,
};
pub use dist_coordinator::CoordinatorCluster;
pub use dist_follower::{FollowerConfig, run_follower};
pub use dist_rendezvous::{
    AcceptedFollowers, CoordinatorRendezvous, DEFAULT_CONTROL_IO_TIMEOUT,
    DEFAULT_RENDEZVOUS_TIMEOUT,
};
pub use engine::EngineHandle;
pub use health::EngineHealth;
pub use policy::{
    AdmissionContext, DecodeRoute, DecodeRouteContext, DefaultSchedulerPolicy, DraftWidthContext,
    SchedulerPolicy, WaitingCandidate,
};
pub use sampler::{DEFAULT_SAMPLING_SEED, SplitMix64, sample_from_topk};
pub use scheduler::Scheduler;
pub use scratch::{SamplingPolicy, SpeculationLimits, StepScratchBuffers};
pub use spec::{
    CopyIndex, LiveWindow, PairState, VERIFY_BATCH_WIDTH_RUNGS, VERIFY_ROW_BUCKETS, VL3_LADDER,
    VerifyLatencyCurve, Vl3Calibrator, allocate_batch_widths_bucketed,
    allocate_batch_widths_marginal, allocate_batch_widths_with_draft,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_sampling_is_greedy() {
        let params = SamplingParams::default();
        assert_eq!(params.temperature, 0.0);
        assert_eq!(params.max_tokens, 256);
    }
}
