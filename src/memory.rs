//! Admission estimates for CUDA work. The driver remains authoritative.
use crate::db::Database;
use anyhow::{bail, Result};
use serde::Serialize;

/// One (dictionary id, tile-relative position) pair per thread and one counter.
pub(crate) fn scan_scratch_bytes(tile: usize) -> u64 {
    (tile as u64).saturating_mul(8).saturating_add(4)
}

/// Directory of half-open dictionary ranges, including the end sentinel.
/// The cap keeps the largest directory at 4 MiB plus one u32.
pub(crate) fn prefix_entries(keys: usize) -> usize {
    if keys == 0 {
        0
    } else {
        keys.min(1 << 18).next_power_of_two() * 4 + 1
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct MemoryPlan {
    pub database_bytes: u64,
    pub scratch_bytes: u64,
    pub query_bytes: u64,
    pub traceback_bytes: u64,
    pub free_bytes: Option<u64>,
    pub limit_bytes: Option<u64>,
    pub reused: bool,
    #[serde(default)]
    pub resident_bytes: u64,
}

impl MemoryPlan {
    /// Fixed buffer budget for one scan, before the dictionary, query bases,
    /// extra masks and CUDA context. Uses only manifest data.
    pub fn scan_floor(bases: u64, tile: usize, dp: bool) -> Self {
        Self {
            database_bytes: bases.div_ceil(4) + bases.div_ceil(8),
            scratch_bytes: scan_scratch_bytes(tile),
            traceback_bytes: if dp { 1 << 30 } else { 0 },
            ..Self::default()
        }
    }

    pub fn search(
        db: &Database,
        tile: usize,
        keys: usize,
        bases: usize,
        dp: bool,
        limit: Option<u64>,
    ) -> Self {
        Self {
            database_bytes: (db.packed.len() + db.ambiguity.len()) as u64,
            query_bytes: (keys as u64)
                .saturating_mul(8)
                .saturating_add((prefix_entries(keys) as u64) * 4)
                .saturating_add(bases as u64),
            limit_bytes: limit,
            ..Self::scan_floor(db.manifest.total_bases, tile, dp)
        }
    }

    pub fn required(&self) -> u64 {
        self.database_bytes
            .saturating_add(self.scratch_bytes)
            .saturating_add(self.query_bytes)
            .saturating_add(self.traceback_bytes)
    }

    pub fn admit(&self) -> Result<()> {
        if let Some(limit) = self.limit_bytes {
            if self.required() > limit {
                bail!("estimated CUDA buffers require {} bytes, above the configured VRAM budget of {limit} bytes",self.required());
            }
        }
        let incremental = self.required().saturating_sub(self.resident_bytes);
        if let Some(free) = self.free_bytes {
            if incremental > free {
                bail!("estimated CUDA allocation requires {incremental} bytes, only {free} bytes free; free GPU memory or select another CUDA device");
            }
        }
        Ok(())
    }
    pub(crate) fn check_device(&mut self, context: &cudarc::driver::CudaContext) -> Result<()> {
        context.bind_to_thread()?;
        self.free_bytes = Some(context.mem_get_info()?.0 as u64);
        self.admit()
    }
}
