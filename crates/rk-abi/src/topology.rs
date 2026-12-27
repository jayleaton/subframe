//! Multi-rank TP/PP/EP topology derivation and rank-coordinate helpers for [`TopologyConfig`].

use crate::config::TopologyConfig;
use crate::consts::{SF_COMM_NONE, SF_KV_GROUP_EVEN_SHARD, comm_transport_str};
use crate::error::AbiError;

impl TopologyConfig {
    /// Construct and validate a [`TopologyConfig`] from parallelism dimensions and `global_rank`.
    ///
    /// Canonical rank ordering keeps tensor-parallel ranks innermost so TP peers share the
    /// fastest local interconnect, followed by EP, with pipeline stages outermost:
    /// `global_rank = (pp_rank * ep_size + ep_rank) * tp_size + tp_rank`.
    pub fn from_dims(
        tp_size: u32,
        pp_size: u32,
        ep_size: u32,
        global_rank: u32,
        comm_transport: u32,
        rendezvous_addr: Option<String>,
        rendezvous_port: u32,
    ) -> Result<Self, AbiError> {
        let world_size = tp_size
            .checked_mul(pp_size)
            .and_then(|v| v.checked_mul(ep_size))
            .ok_or(AbiError::InvalidConfig {
                field: "topology.world_size",
                reason: "tp_size * pp_size * ep_size overflows u32".to_string(),
            })?;
        if world_size == 0 {
            return Err(AbiError::InvalidConfig {
                field: "topology.sizes",
                reason: "tp_size, pp_size, and ep_size must all be >= 1".to_string(),
            });
        }
        let tp_ep = tp_size.saturating_mul(ep_size);
        let tp_rank = global_rank % tp_size;
        let ep_rank = (global_rank / tp_size) % ep_size;
        let pp_rank = global_rank / tp_ep;

        let effective_transport = if world_size == 1 {
            SF_COMM_NONE
        } else {
            comm_transport
        };

        let topo = Self {
            tp_size,
            pp_size,
            ep_size,
            tp_rank,
            pp_rank,
            ep_rank,
            world_size,
            global_rank,
            comm_transport: effective_transport,
            kv_group_mode: SF_KV_GROUP_EVEN_SHARD,
            kv_group_start: 0,
            kv_group_count: 0,
            rendezvous_port: if world_size == 1 { 0 } else { rendezvous_port },
            rendezvous_addr: if world_size == 1 {
                None
            } else {
                rendezvous_addr
            },
        };
        topo.validate()?;
        Ok(topo)
    }

    /// Derive the validated [`TopologyConfig`] for another `global_rank` in the same world.
    pub fn for_rank(&self, global_rank: u32) -> Result<Self, AbiError> {
        if self.tp_size == 0 || self.pp_size == 0 || self.ep_size == 0 {
            return Err(AbiError::InvalidConfig {
                field: "topology.sizes",
                reason: "tp_size, pp_size, and ep_size must all be >= 1".to_string(),
            });
        }
        let tp_ep = self.tp_size.saturating_mul(self.ep_size);
        let mut next = self.clone();
        next.global_rank = global_rank;
        next.tp_rank = global_rank % self.tp_size;
        next.ep_rank = (global_rank / self.tp_size) % self.ep_size;
        next.pp_rank = global_rank / tp_ep;
        next.validate()?;
        Ok(next)
    }

    /// Whether this topology spans multiple ranks (`world_size > 1`).
    #[must_use]
    pub const fn is_distributed(&self) -> bool {
        self.world_size > 1
    }

    /// Whether this rank is the coordinator (`global_rank == 0`).
    #[must_use]
    pub const fn is_coordinator(&self) -> bool {
        self.global_rank == 0
    }

    /// Whether this rank belongs to the terminal pipeline stage (`pp_rank == pp_size - 1`).
    #[must_use]
    pub const fn is_pp_terminal(&self) -> bool {
        self.pp_size == 0 || self.pp_rank + 1 == self.pp_size
    }

    /// Whether this rank is the designated terminal PP output producer
    /// (`pp_size > 1 && pp_rank == pp_size - 1 && tp_rank == 0 && ep_rank == 0`).
    #[must_use]
    pub const fn is_pp_output_rank(&self) -> bool {
        self.pp_size > 1
            && self.pp_rank + 1 == self.pp_size
            && self.tp_rank == 0
            && self.ep_rank == 0
    }

    /// Global rank that produces final tokens/logits for the coordinator.
    ///
    /// For `pp_size == 1`, returns `0` (the coordinator reads its own core directly).
    /// For `pp_size > 1`, returns the rank with `pp_rank == pp_size - 1, tp_rank == 0, ep_rank == 0`.
    #[must_use]
    pub const fn pp_output_global_rank(&self) -> u32 {
        if self.pp_size <= 1 {
            0
        } else {
            (self.pp_size - 1) * self.ep_size * self.tp_size
        }
    }

    /// Canonical lowercase transport name for JSON/CLI telemetry.
    #[must_use]
    pub const fn comm_transport_name(&self) -> &'static str {
        comm_transport_str(self.comm_transport)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::consts::SF_COMM_PCIE_P2P;

    #[test]
    fn from_dims_computes_canonical_tp_ep_pp_coordinates() {
        // Hybrid TP4 x PP2 (world_size = 8)
        let r0 = TopologyConfig::from_dims(4, 2, 1, 0, SF_COMM_PCIE_P2P, None, 0).unwrap();
        assert_eq!(r0.world_size, 8);
        assert_eq!((r0.tp_rank, r0.pp_rank, r0.ep_rank), (0, 0, 0));
        assert!(r0.is_distributed());
        assert!(r0.is_coordinator());
        assert!(!r0.is_pp_terminal());
        assert_eq!(r0.pp_output_global_rank(), 4);

        let r4 = r0.for_rank(4).unwrap();
        assert_eq!((r4.tp_rank, r4.pp_rank, r4.ep_rank), (0, 1, 0));
        assert!(r4.is_pp_terminal());
        assert!(r4.is_pp_output_rank());

        let r7 = r0.for_rank(7).unwrap();
        assert_eq!((r7.tp_rank, r7.pp_rank, r7.ep_rank), (3, 1, 0));
        assert!(r7.is_pp_terminal());
        assert!(!r7.is_pp_output_rank());
    }

    #[test]
    fn tp_only_output_rank_is_coordinator() {
        let tp8 = TopologyConfig::from_dims(8, 1, 1, 0, SF_COMM_PCIE_P2P, None, 0).unwrap();
        assert_eq!(tp8.pp_output_global_rank(), 0);
        assert!(tp8.is_pp_terminal());
        assert!(!tp8.is_pp_output_rank());
    }
}
