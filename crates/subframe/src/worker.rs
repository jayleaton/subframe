//! High-level ergonomic `Worker::builder(core)` API for headless multi-rank followers.

use crate::server::{CoreSource, ServerError};
use rk_abi::{CoreCreateConfig, TopologyConfig, WeightLoadConfig};
use rk_scheduler::{DEFAULT_RENDEZVOUS_TIMEOUT, DrafterLoadConfig, FollowerConfig, run_follower};
use std::time::Duration;

const DEFAULT_MAX_BATCH_SIZE: usize = 16;
const DEFAULT_MAX_CONTEXT_TOKENS: usize = 49_152;

/// Builder for running a headless multi-rank follower (`global_rank >= 1`) that connects to
/// Rank 0's control-plane rendezvous and executes broadcasted slot/step/reload commands.
pub struct WorkerBuilder {
    core: CoreSource,
    model_dir: String,
    aux_dir: Option<String>,
    spill_dir: Option<String>,
    device_index: u32,
    max_batch_size: usize,
    max_context_tokens: usize,
    core_options_json: Option<String>,
    drafter: Option<DrafterLoadConfig>,
    topology: Option<TopologyConfig>,
    rendezvous_addr: Option<String>,
    connect_timeout: Duration,
}

impl WorkerBuilder {
    #[must_use]
    pub fn new(core: impl Into<CoreSource>) -> Self {
        Self {
            core: core.into(),
            model_dir: "mock/weights".to_string(),
            aux_dir: None,
            spill_dir: None,
            device_index: 0,
            max_batch_size: DEFAULT_MAX_BATCH_SIZE,
            max_context_tokens: DEFAULT_MAX_CONTEXT_TOKENS,
            core_options_json: None,
            drafter: None,
            topology: None,
            rendezvous_addr: None,
            connect_timeout: DEFAULT_RENDEZVOUS_TIMEOUT,
        }
    }

    #[must_use]
    pub fn model_dir(mut self, dir: impl Into<String>) -> Self {
        self.model_dir = dir.into();
        self
    }

    #[must_use]
    pub fn aux_dir(mut self, dir: impl Into<String>) -> Self {
        self.aux_dir = Some(dir.into());
        self
    }

    #[must_use]
    pub fn spill_dir(mut self, dir: impl Into<String>) -> Self {
        self.spill_dir = Some(dir.into());
        self
    }

    #[must_use]
    pub fn device(mut self, device_index: u32) -> Self {
        self.device_index = device_index;
        self
    }

    #[must_use]
    pub fn max_batch_size(mut self, max_batch_size: usize) -> Self {
        self.max_batch_size = max_batch_size;
        self
    }

    #[must_use]
    pub fn max_context_tokens(mut self, max_context_tokens: usize) -> Self {
        self.max_context_tokens = max_context_tokens;
        self
    }

    #[must_use]
    pub fn core_options_json(mut self, json: impl Into<String>) -> Self {
        self.core_options_json = Some(json.into());
        self
    }

    #[must_use]
    pub fn drafter(mut self, drafter: DrafterLoadConfig) -> Self {
        self.drafter = Some(drafter);
        self
    }

    #[must_use]
    pub fn topology(mut self, topology: TopologyConfig) -> Self {
        self.topology = Some(topology);
        self
    }

    #[must_use]
    pub fn rendezvous(mut self, addr: impl Into<String>) -> Self {
        self.rendezvous_addr = Some(addr.into());
        self
    }

    #[must_use]
    pub fn connect_timeout(mut self, timeout: Duration) -> Self {
        self.connect_timeout = timeout;
        self
    }

    /// Connect to Rank 0's rendezvous and run the headless follower loop until clean shutdown.
    pub fn run(self) -> Result<(), ServerError> {
        let topo = self
            .topology
            .ok_or_else(|| ServerError::new("worker requires a multi-rank TopologyConfig"))?;
        topo.validate()
            .map_err(|err| ServerError::new(format!("invalid worker topology: {err}")))?;
        if !topo.is_distributed() || topo.global_rank == 0 {
            return Err(ServerError::new(format!(
                "worker requires world_size > 1 and global_rank >= 1 (got rank {}/{})",
                topo.global_rank, topo.world_size
            )));
        }

        let rendezvous_addr = match self.rendezvous_addr {
            Some(addr) => addr,
            None => {
                let host = topo
                    .rendezvous_addr
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| {
                        ServerError::new(
                            "worker requires rendezvous address (`--rendezvous host:port`)",
                        )
                    })?;
                if topo.rendezvous_port == 0 {
                    return Err(ServerError::new(
                        "worker requires non-zero rendezvous port (`--rendezvous host:port`)",
                    ));
                }
                format!("{host}:{}", topo.rendezvous_port)
            }
        };

        let lib = self.core.resolve()?;
        let create_cfg = CoreCreateConfig {
            device_index: self.device_index,
            max_batch_slots: self.max_batch_size.min(u32::MAX as usize) as u32,
            max_seq_len: self.max_context_tokens.min(u32::MAX as usize) as u32,
            topology: Some(topo),
            core_options_json: self.core_options_json,
            ..Default::default()
        };
        let weight_cfg = WeightLoadConfig {
            model_dir: self.model_dir,
            aux_dir: self.aux_dir,
            spill_dir: self.spill_dir,
            flags: 0,
        };
        let mut follower_cfg = FollowerConfig::new(lib, create_cfg, weight_cfg, rendezvous_addr);
        follower_cfg.drafter_cfg = self.drafter;
        follower_cfg.connect_timeout = self.connect_timeout;

        run_follower(follower_cfg).map_err(|err| ServerError::new(err.to_string()))
    }
}

/// Entrypoint for launching a headless multi-rank SubFrame worker.
pub struct Worker;

impl Worker {
    /// Start configuring a headless follower worker over a static vtable or loaded [`CoreLibrary`].
    #[must_use]
    pub fn builder(core: impl Into<CoreSource>) -> WorkerBuilder {
        WorkerBuilder::new(core)
    }
}
