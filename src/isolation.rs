//! Process isolation for analysis of untrusted input.
//!
//! The MCP server keeps the transport, sessions and scheduling, and runs
//! each tool call that may parse an input in a separate worker process: the
//! same executable started in worker mode. A worker that overflows its
//! stack, runs out of memory, hangs past its deadline, crashes or sends a
//! malformed reply fails only the call it was running; the server reports
//! that call as failed with the reason and starts a new worker.
//!
//! - [`protocol`]: length-prefixed JSON frames over the worker's stdin and
//!   stdout, with size caps and strict parsing on both sides.
//! - [`pool`]: the parent side (scheduling, deadlines, failure reports,
//!   memory of inputs that keep killing workers).
//! - [`worker`]: the worker side.
//! - [`os_limits`]: Job Objects on Windows, resource limits on Unix.

#[cfg(any(zword_linux, zword_android))]
mod cgroup;
pub mod os_limits;
#[cfg(feature = "server")]
pub mod pool;
pub mod protocol;
#[cfg(feature = "server")]
pub mod worker;

/// Default size of the pool's memory limit per worker: the workers together
/// may commit at most half of physical memory, and each gets between 1 GiB
/// (more than ten times the peak resident set of the benchmark sweeps) and
/// 4 GiB. Without a physical memory figure, 2 GiB.
pub fn default_memory_limit(workers: usize) -> u64 {
    const GIB: u64 = 1024 * 1024 * 1024;
    match os_limits::physical_memory() {
        Some(physical) => (physical / 2 / workers.max(1) as u64).clamp(GIB, 4 * GIB),
        None => 2 * GIB,
    }
}
