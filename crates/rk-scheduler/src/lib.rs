//! Continuous batch scheduler configuration, sampling parameters, and slot lifecycle state.

use rk_kv::KvBudget;

/// Monotonic identifier assigned to an admitted inference request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RequestId(pub u64);

/// Deterministic sampling configuration for a single request.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingParams {
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub seed: Option<u64>,
    pub ignore_eos: bool,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            max_tokens: 256,
            temperature: 0.0,
            top_p: 1.0,
            seed: None,
            ignore_eos: false,
        }
    }
}

/// Terminal reason a sequence exited the scheduler.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
    ToolCalls,
    Cancelled,
}

/// Static scheduler limits configured at server boot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SchedulerConfig {
    pub max_batch_size: usize,
    pub max_context_tokens: usize,
    pub kv_budget: KvBudget,
}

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
