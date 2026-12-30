//! Global GPU-driven indirect dispatch, indirect draw-count, and direct count guard.
//!
//! Routes every indirect compute dispatch, cached mesh indirect draw count, and
//! replay mesh indirect count through a single validation/clamping path backed
//! by a device-local `INDIRECT_BUFFER` staging buffer and a host-visible
//! diagnostic log buffer. Also enforces CPU-side caps on direct draw/dispatch
//! counts and emits targeted producer->consumer barriers so compute writes to
//! indirect buffers remain visible when `OLDWOLF_SYNC_SHADER_BUFFERS=0`.

use std::{
    collections::HashSet,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
};

use anyhow::{Context, Result};
use ash::vk;

use crate::{
    gpu::Gpu,
    memory::{Buffer, Placement},
};

use super::Device;

const GUARD_DISPATCH_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_indirect_guard_dispatch.spv"));
const GUARD_DISPATCH_BATCH_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_indirect_guard_dispatch_batch.spv"));
const GUARD_MESH_BATCH_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_indirect_guard_mesh_batch.spv"));
const GUARD_MESH_LANES_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_indirect_guard_mesh_lanes.spv"));

const STAGING_BYTES: u64 = 4 << 20; // 262,144 16-byte slots / 131,072 command slots
const JOBS_BYTES: u64 = 1 << 20; // 32,768 jobs * 32 bytes
const LOG_BYTES: u64 = 4096; // 16-byte header + 64 * 32-byte records
const MAX_LOG_RECORDS: usize = 64;
const UPDATE_CHUNK_BYTES: usize = 65_536;

const DEFAULT_MAX_DISPATCH_DIM: u32 = 65_535;
const DEFAULT_MAX_DISPATCH_TOTAL: u32 = 262_144;
const DEFAULT_MAX_MESH_GROUPS: u32 = 16_384;
const DEFAULT_MAX_REPLAY_GROUPS: u32 = 4_096;
const DEFAULT_GARBAGE_THRESHOLD: u32 = 0x0010_0000;
const DEFAULT_MAX_DIRECT_VERTS: u32 = 67_108_864;
const DEFAULT_MAX_DIRECT_INSTANCES: u32 = 65_535;
const DEFAULT_MAX_DRAW_VERTS: u32 = 4 << 20;
const PUSH_BYTES: u32 = 64;

#[derive(Clone, Copy)]
struct Config {
    enabled: bool,
    sync: bool,
    max_dispatch_dim: u32,
    max_dispatch_total: u32,
    max_mesh_groups: u32,
    max_replay_groups: u32,
    garbage_threshold: u32,
    max_direct_verts: u32,
    max_direct_instances: u32,
    /// Vertices times instances of one draw whose counts the GPU wrote.
    max_draw_verts: u32,
}

fn parse_env_u32(name: &str, default: u32) -> u32 {
    std::env::var(name)
        .ok()
        .and_then(|raw| {
            let s = raw.trim();
            if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
                u32::from_str_radix(hex, 16).ok()
            } else {
                s.parse::<u32>().ok()
            }
        })
        .filter(|&v| v > 0)
        .unwrap_or(default)
}

/// OLDWOLF_TRACE_INDIRECT_ARGS=<hex prefix>[,...]: indirect compute
/// dispatches whose shader hash starts with one of these log their guest
/// group counts every time (reason=traced), not only when malformed.
fn traced_site(label: &str) -> bool {
    static PREFIXES: OnceLock<Vec<String>> = OnceLock::new();
    prefix_listed(&PREFIXES, "OLDWOLF_TRACE_INDIRECT_ARGS", label)
}

fn prefix_listed(cell: &'static OnceLock<Vec<String>>, var: &str, label: &str) -> bool {
    let list = cell.get_or_init(|| {
        std::env::var(var)
            .unwrap_or_default()
            .split(',')
            .map(|p| p.trim().to_ascii_lowercase())
            .filter(|p| p.len() >= 4)
            .collect()
    });
    !list.is_empty() && {
        let label = label.trim_start_matches("vs=");
        list.iter().any(|p| label.starts_with(p.as_str()))
    }
}

/// A mesh draw whose vertex stage OLDWOLF_TRACE_MESH_ARGS lists.
pub(in crate::direct) fn mesh_traced(label: &str) -> bool {
    static MESH: OnceLock<Vec<String>> = OnceLock::new();
    prefix_listed(&MESH, "OLDWOLF_TRACE_MESH_ARGS", label)
}

/// Sanitized group counts of guarded indirect batches, copied to host memory
/// and printed once the work has retired (first 64 per list):
/// OLDWOLF_TRACE_MESH_ARGS=<vs hash prefix>[,...] for batched mesh draws
/// (passes that run for seconds), OLDWOLF_TRACE_INDIRECT_ARGS for compute.
pub(in crate::direct) unsafe fn trace_staged_args(
    device: &Device, d: &ash::Device, cmd: vk::CommandBuffer, label: &str,
    staged: &(Arc<Buffer>, u64), count: u32, frame: u64,
) {
    use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    static MESH_CAPTURES: AtomicU32 = AtomicU32::new(0);
    static COMPUTE_CAPTURES: AtomicU32 = AtomicU32::new(0);
    let captures = if mesh_traced(label) {
        &MESH_CAPTURES
    } else if traced_site(label) {
        &COMPUTE_CAPTURES
    } else {
        return;
    };
    if count == 0 || captures.fetch_add(1, Relaxed) >= 64 {
        return;
    }
    let count = count.min(4096);
    let bytes = u64::from(count) * u64::from(COMMAND_STRIDE);
    let Ok(host) = Buffer::new(&device.gpu, bytes, Placement::Mapped) else { return };
    let Some(base) = host.coherent_address() else { return };
    // 0xFFFFFFFF is no sanitized count: the first word changes once the copy ran.
    unsafe { std::ptr::write_bytes(base.as_ptr().cast::<u8>(), 0xFF, bytes as usize) };
    unsafe {
        let pre = [vk::MemoryBarrier2::default()
            .src_stage_mask(S::COMPUTE_SHADER)
            .src_access_mask(crate::gpu::SHADER_WRITES)
            .dst_stage_mask(S::COPY)
            .dst_access_mask(A::TRANSFER_READ)];
        d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&pre));
        d.cmd_copy_buffer(cmd, staged.0.handle, host.handle,
            &[vk::BufferCopy { src_offset: staged.1, dst_offset: 0, size: bytes }]);
    }
    let mut guard = device.indirect_guard.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(rt) = &mut *guard {
        rt.mesh_reads.push((host, label.chars().take(60).collect(), frame, count, 8));
    }
}

/// Copy guarded `MeshLaunch::Indirect` draw counts (16-byte slots in `staging`)
/// for traced mesh shaders so `flush_logs` prints their GPU-side group counts.
/// Zero overhead when `OLDWOLF_TRACE_MESH_ARGS` is unset.
pub(in crate::direct) unsafe fn trace_indirect_mesh_counts(
    device: &Device,
    d: &ash::Device,
    cmd: vk::CommandBuffer,
    staging: &Arc<Buffer>,
    traced: &[(u64, &str)],
    frame: u64,
) {
    use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    static CAPTURES: AtomicU32 = AtomicU32::new(0);
    if traced.is_empty() || CAPTURES.fetch_add(1, Relaxed) >= 64 {
        return;
    }
    let count = traced.len().min(256) as u32;
    let bytes = u64::from(count) * 16;
    let Ok(host) = Buffer::new(&device.gpu, bytes, Placement::Mapped) else { return };
    let Some(base) = host.coherent_address() else { return };
    unsafe { std::ptr::write_bytes(base.as_ptr().cast::<u8>(), 0xFF, bytes as usize) };
    let regions: Vec<vk::BufferCopy> = traced[..count as usize]
        .iter()
        .enumerate()
        .map(|(i, &(src_offset, _))| vk::BufferCopy {
            src_offset,
            dst_offset: (i as u64) * 16,
            size: 16,
        })
        .collect();
    unsafe {
        let pre = [vk::MemoryBarrier2::default()
            .src_stage_mask(S::COMPUTE_SHADER)
            .src_access_mask(crate::gpu::SHADER_WRITES)
            .dst_stage_mask(S::COPY)
            .dst_access_mask(A::TRANSFER_READ)];
        d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&pre));
        d.cmd_copy_buffer(cmd, staging.handle, host.handle, &regions);
    }
    let label = traced[0].1.trim_start_matches("vs=").chars().take(60).collect();
    let mut guard = device.indirect_guard.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(rt) = guard.as_mut() {
        rt.mesh_reads.push((host, label, frame, count, 4));
    }
}

fn config() -> Config {
    static CONFIG: OnceLock<Config> = OnceLock::new();
    *CONFIG.get_or_init(|| {
        let enabled = std::env::var_os("OLDWOLF_INDIRECT_GUARD").is_none_or(|v| v != "0");
        let sync = match std::env::var_os("OLDWOLF_INDIRECT_SYNC") {
            Some(v) => v != "0",
            None => enabled && !super::sync_shader_buffers(),
        };
        let max_mesh_groups = parse_env_u32("OLDWOLF_INDIRECT_MAX_MESH_GROUPS", DEFAULT_MAX_MESH_GROUPS);
        let max_replay_groups =
            parse_env_u32("OLDWOLF_INDIRECT_MAX_REPLAY_GROUPS", DEFAULT_MAX_REPLAY_GROUPS)
                .min(max_mesh_groups);
        let cfg = Config {
            enabled,
            sync,
            max_dispatch_dim: parse_env_u32("OLDWOLF_INDIRECT_MAX_DISPATCH_DIM", DEFAULT_MAX_DISPATCH_DIM),
            max_dispatch_total: parse_env_u32("OLDWOLF_INDIRECT_MAX_DISPATCH_TOTAL", DEFAULT_MAX_DISPATCH_TOTAL),
            max_mesh_groups,
            max_replay_groups,
            garbage_threshold: parse_env_u32("OLDWOLF_INDIRECT_GARBAGE_THRESHOLD", DEFAULT_GARBAGE_THRESHOLD),
            max_direct_verts: parse_env_u32("OLDWOLF_INDIRECT_MAX_DIRECT_VERTS", DEFAULT_MAX_DIRECT_VERTS),
            max_direct_instances: parse_env_u32("OLDWOLF_INDIRECT_MAX_INSTANCES", DEFAULT_MAX_DIRECT_INSTANCES),
            max_draw_verts: parse_env_u32("OLDWOLF_INDIRECT_MAX_DRAW_VERTS", DEFAULT_MAX_DRAW_VERTS),
        };
        if cfg.enabled || cfg.sync {
            println!(
                "oldwolf indirect guard | enabled={} sync={} max-dispatch-dim={} max-dispatch-total={} max-mesh-groups={} max-replay-groups={} max-draw-verts={} garbage-thresh={:#x}",
                cfg.enabled,
                cfg.sync,
                cfg.max_dispatch_dim,
                cfg.max_dispatch_total,
                cfg.max_mesh_groups,
                cfg.max_replay_groups,
                cfg.max_draw_verts,
                cfg.garbage_threshold,
            );
        }
        cfg
    })
}

pub(in crate::direct) fn enabled() -> bool {
    config().enabled
}

/// `OLDWOLF_BATCH_INDIRECT_GUARD=1`: pre-guard independent single-indirect
/// compute dispatches of ONE shader that follow each other, in one parallel
/// compute pass, so they overlap instead of draining compute waves per dispatch.
/// Where the shader changes the full wait of the single guard stays: the title's
/// cull passes write arguments and lists through tables, which no root range
/// shows, and without that wait the card hung (core2-35). Default OFF.
pub(in crate::direct) fn batch_indirect_guard() -> bool {
    static SAID: std::sync::Once = std::sync::Once::new();
    let on = crate::live::on(crate::live::Id::BatchIndirectGuard);
    if on {
        SAID.call_once(|| eprintln!("oldwolf batch indirect guard | enabled=1"));
    }
    on
}

/// The fog and lit air of a frame (`FOG_STEPS_TOGETHER`): one dispatch for each
/// class of tile, in the title's order. It sets no barrier between them, their
/// sizes are written by one pass before the first, and on the console they
/// overlap. Each was some 2 ms by itself for a handful of waves.
const FOG_STEPS: [&str; 36] = [
    "6cf20ca01ac0fb8a", "ab58c9ad29b27e89", "a6eb39eb6bfe317b", "47c6d633b0ce222a",
    "639bee96a6188398", "f9f8fe1ca6a7a59b", "2c82786ac14d6555", "d4f6feb2f24c3610",
    "808822acaffd6701", "02c63cb10d07d389", "dd0d035e3bfe807b", "607894e4557fe42b",
    "2f5e32bb318ea9da", "a12fa9d603951778", "d1fcdc5d2ef562ad", "67c7adf8860414ca",
    "e973825fc2848474", "61603e68ad3112ff", "d1489debed1488f9", "77f4fa2b3e4b702e",
    "013dd4c692a01da7", "3075cea79f6b6140", "c77cfa371e7021bd", "9d9a046b2be7a7c6",
    "f22d0adbb6e39b2f", "8d456663f8c39395", "886655cc1fbc24c2", "c9d5b71a9a0052da",
    "18600dca290ef6aa", "9306425d9a310e1f", "1ae36c49cfcd1399", "eb9fd0addd712491",
    "12e2797002edac78", "ddac19d3b6600d40", "779ced9014cce556", "5fe725d5302be56c",
];

pub(in crate::direct) fn fog_step(name: &str) -> bool {
    name.get(..16).is_some_and(|key| FOG_STEPS.contains(&key))
}

pub(in crate::direct) fn fog_together() -> bool {
    crate::live::on(crate::live::Id::FogStepsTogether) && enabled()
}

/// Abstract summary of one command for barrier-free indirect-guard batching.
#[derive(Clone, Debug)]
pub(in crate::direct) enum GuardPlanOp {
    /// Any title barrier, draw, copy, write, wait, or non-batchable command: always ends the run.
    BarrierOrOther,
    /// A `NativeDispatch` command.
    Dispatch {
        cmd_index: usize,
        may_write: bool,
        write_ranges: Vec<(u64, u64)>,
        /// Guest byte range `[start, end)` of a single-indirect dispatch's arguments, if eligible.
        indirect_arg: Option<(u64, u64)>,
        /// True when the dispatch cannot be grouped (e.g. `split` profiling, `cs_fill_after`, `ambient`, multi-cmd).
        must_break: bool,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::direct) struct GuardRunPlan {
    pub(in crate::direct) run_end: usize,
    pub(in crate::direct) batch_cmds: Vec<usize>,
    /// True if stopped early before an indirect dispatch whose argument range overlaps a known
    /// write from an earlier dispatch in the same barrier-free run.
    pub(in crate::direct) intra_raw_break: bool,
}

fn ranges_overlap(a: (u64, u64), b: (u64, u64)) -> bool {
    a.0 != 0 && b.0 != 0 && a.1 > a.0 && b.1 > b.0 && a.0 < b.1 && b.0 < a.1
}

/// Plan the longest safe barrier-free run starting at `ops[0]` whose eligible
/// single-indirect dispatches can be pre-guarded together before the run.
///
/// Safety invariants:
/// - Never crosses any `BarrierOrOther` (including `PipelineSync`, draws, copies, writes, waits).
/// - Under `order_writes` (`Core2TitleSync=0`) or `feeds_cut`, stops after any writing dispatch.
/// - Even without a title barrier, stops before an indirect dispatch if its indirect argument
///   range overlaps any known writable range of an earlier dispatch in the run (`intra_raw_break`).
pub(in crate::direct) fn plan_indirect_guard_run(
    ops: &[GuardPlanOp],
    order_writes: bool,
    feeds_cut: bool,
) -> GuardRunPlan {
    let mut written: Vec<(u64, u64)> = Vec::new();
    let mut batch_cmds: Vec<usize> = Vec::new();
    let mut run_end = 0usize;
    let mut intra_raw_break = false;
    for (i, op) in ops.iter().enumerate() {
        match op {
            GuardPlanOp::BarrierOrOther => break,
            GuardPlanOp::Dispatch {
                cmd_index,
                may_write,
                write_ranges,
                indirect_arg,
                must_break,
            } => {
                if *must_break {
                    if i == 0 {
                        run_end = 1;
                    }
                    break;
                }
                if let Some(arg_range) = *indirect_arg {
                    if written.iter().any(|&w| ranges_overlap(w, arg_range)) {
                        intra_raw_break = true;
                        break;
                    }
                    batch_cmds.push(*cmd_index);
                }
                for &w in write_ranges {
                    if w.0 != 0 && w.1 > w.0 {
                        written.push(w);
                    }
                }
                run_end = i + 1;
                if *may_write && (order_writes || feeds_cut) {
                    break;
                }
            }
        }
    }
    GuardRunPlan { run_end, batch_cmds, intra_raw_break }
}

/// The console launches X mesh groups and ignores Y and Z: the title writes (X, 0, 0) for terrain, sand
/// and character meshes. `OLDWOLF_MESH_X_ONLY=0` rejects those records again.
pub(in crate::direct) fn mesh_x_only() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_MESH_X_ONLY").is_none_or(|v| v != "0"))
}

/// Not where only the title's waits count: it has a barrier of its own between
/// writing arguments and using them.
pub(in crate::direct) fn sync_enabled() -> bool {
    config().sync && !super::core2::waits::title_only()
}

pub(in crate::direct) fn max_mesh_groups() -> u32 {
    config().max_mesh_groups
}

pub(in crate::direct) fn max_replay_groups() -> u32 {
    config().max_replay_groups
}

pub(in crate::direct) fn garbage_threshold() -> u32 {
    config().garbage_threshold
}

/// Targeted UAV-write -> indirect/mesh/compute consumer barrier.
/// Keeps compute-produced indirect args, draw counts, and mesh lists visible
/// even when `OLDWOLF_SYNC_SHADER_BUFFERS=0`.
pub(in crate::direct) unsafe fn emit_sync_barrier(d: &ash::Device, cmd: vk::CommandBuffer) {
    if !sync_enabled() {
        return;
    }
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    if super::core2::waits::is_aside() {
        let barrier = [vk::MemoryBarrier2::default()
            .src_stage_mask(S::ALL_COMMANDS)
            .src_access_mask(A::MEMORY_WRITE)
            .dst_stage_mask(S::ALL_COMMANDS)
            .dst_access_mask(A::MEMORY_READ | A::MEMORY_WRITE)];
        unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&barrier)) };
        return;
    }
    let barrier = [vk::MemoryBarrier2::default()
        .src_stage_mask(S::COMPUTE_SHADER | S::ALL_GRAPHICS | S::ALL_TRANSFER)
        .src_access_mask(A::SHADER_STORAGE_WRITE | A::TRANSFER_WRITE | A::MEMORY_WRITE)
        .dst_stage_mask(S::COMPUTE_SHADER | S::DRAW_INDIRECT | S::VERTEX_SHADER | S::INDEX_INPUT)
        .dst_access_mask(
            A::SHADER_STORAGE_READ
                | A::SHADER_STORAGE_WRITE
                | A::INDIRECT_COMMAND_READ
                | A::INDEX_READ
                | A::MEMORY_READ,
        )];
    unsafe {
        d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&barrier));
    }
}

struct SiteInfo {
    label: String,
    args_offset: u64,
    address: u64,
    guest: Option<u64>,
    replay: Option<(u64, super::indirect::Submission, Option<super::indirect::Submission>)>,
    dispatch_trace: Option<crate::memory_trace::IndirectArguments>,
}

pub(in crate::direct) struct Runtime {
    gpu: Arc<Gpu>,
    layout: vk::PipelineLayout,
    dispatch_pipeline: vk::Pipeline,
    dispatch_batch_pipeline: Option<vk::Pipeline>,
    mesh_batch_pipeline: vk::Pipeline,
    mesh_lanes_pipeline: Option<vk::Pipeline>,
    commands_pipeline: Option<vk::Pipeline>,
    staging: Arc<Buffer>,
    jobs: Arc<Buffer>,
    log_buf: Arc<Buffer>,
    staging_cursor: u64,
    jobs_cursor: u64,
    sites: Vec<SiteInfo>,
    site_ids: std::collections::HashMap<String, u32>,
    lasting_sites: bool,
    seen_sites: HashSet<(u32, String, u32)>,
    total_logged: u64,
    /// OLDWOLF_TRACE_MESH_ARGS captures: (host copy, label, frame, draws, stride_dwords).
    mesh_reads: Vec<(Buffer, String, u64, u32, usize)>,
}

impl Drop for Runtime {
    fn drop(&mut self) {
        let d = &self.gpu.device;
        unsafe {
            d.destroy_pipeline(self.dispatch_pipeline, None);
            if let Some(pipeline) = self.dispatch_batch_pipeline {
                d.destroy_pipeline(pipeline, None);
            }
            d.destroy_pipeline(self.mesh_batch_pipeline, None);
            if let Some(pipeline) = self.mesh_lanes_pipeline {
                d.destroy_pipeline(pipeline, None);
            }
            if let Some(pipeline) = self.commands_pipeline {
                d.destroy_pipeline(pipeline, None);
            }
            d.destroy_pipeline_layout(self.layout, None);
        }
    }
}

fn create_pipeline(d: &ash::Device, layout: vk::PipelineLayout, bytes: &[u8], entry: &std::ffi::CStr) -> Result<vk::Pipeline> {
    let stage = vk::ShaderStageFlags::COMPUTE;
            let words = ash::util::read_spv(&mut std::io::Cursor::new(bytes))?;
            let module = unsafe {
                d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
            }?;
            let ci = vk::ComputePipelineCreateInfo::default()
                .layout(layout)
                .stage(
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(stage)
                        .module(module)
                        .name(entry),
                );
            let key = crate::pipeline_journal::compute_key(&words, entry);
            let created = unsafe {
                crate::pipeline_journal::compute(d, vk::PipelineCache::null(), key, "indirect guard", &ci)
            };
            unsafe { d.destroy_shader_module(module, None) };
            unsafe { crate::pipeline_journal::pipeline_result(d, created?) }
                .context("create indirect guard pipeline")
}
 
impl Runtime {
    pub(in crate::direct) fn new(gpu: &Arc<Gpu>) -> Result<Self> {
        let d = &gpu.device;
        let stage = vk::ShaderStageFlags::COMPUTE;
        let push = [vk::PushConstantRange::default().stage_flags(stage).size(PUSH_BYTES)];
        let layout = unsafe {
            d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push),
                None,
            )
        }
        .context("create indirect guard pipeline layout")?;


        let dispatch_pipeline = match create_pipeline(d, layout, GUARD_DISPATCH_SPV, c"guard_dispatch") {
            Ok(p) => p,
            Err(e) => {
                unsafe { d.destroy_pipeline_layout(layout, None) };
                return Err(e);
            }
        };
        let mesh_batch_pipeline = match create_pipeline(d, layout, GUARD_MESH_BATCH_SPV, c"guard_mesh_batch") {
            Ok(p) => p,
            Err(e) => {
                unsafe {
                    d.destroy_pipeline(dispatch_pipeline, None);
                    d.destroy_pipeline_layout(layout, None);
                }
                return Err(e);
            }
        };
        let staging = match Buffer::with_usage(
            gpu,
            STAGING_BYTES,
            Placement::Local,
            vk::BufferUsageFlags::INDIRECT_BUFFER,
        ) {
            Ok(b) => Arc::new(b),
            Err(e) => {
                unsafe {
                    d.destroy_pipeline(mesh_batch_pipeline, None);
                    d.destroy_pipeline(dispatch_pipeline, None);
                    d.destroy_pipeline_layout(layout, None);
                }
                return Err(e);
            }
        };
        let jobs = match Buffer::new(gpu, JOBS_BYTES, Placement::Local) {
            Ok(b) => Arc::new(b),
            Err(e) => {
                unsafe {
                    d.destroy_pipeline(mesh_batch_pipeline, None);
                    d.destroy_pipeline(dispatch_pipeline, None);
                    d.destroy_pipeline_layout(layout, None);
                }
                return Err(e);
            }
        };
        let log_buf = match Buffer::new(gpu, LOG_BYTES, Placement::Mapped) {
            Ok(b) => Arc::new(b),
            Err(e) => {
                unsafe {
                    d.destroy_pipeline(mesh_batch_pipeline, None);
                    d.destroy_pipeline(dispatch_pipeline, None);
                    d.destroy_pipeline_layout(layout, None);
                }
                return Err(e);
            }
        };

        let mut rt = Self {
            gpu: gpu.clone(),
            layout,
            dispatch_pipeline,
            dispatch_batch_pipeline: None,
            mesh_batch_pipeline,
            mesh_lanes_pipeline: None,
            commands_pipeline: None,
            staging,
            jobs,
            log_buf,
            staging_cursor: 0,
            jobs_cursor: 0,
            sites: Vec::new(),
            site_ids: Default::default(),
            lasting_sites: false,
            seen_sites: HashSet::new(),
            total_logged: 0,
            mesh_reads: Vec::new(),
        };
        rt.reset_log_header();
        Ok(rt)
    }

    fn reset_log_header(&mut self) {
        if let Some(base) = self.log_buf.coherent_address() {
            let header = [0u32, garbage_threshold(), 0, 0];
            unsafe {
                std::ptr::copy_nonoverlapping(header.as_ptr(), base.as_ptr().cast::<u32>(), 4);
            }
        }
    }

    fn begin_batch(&mut self) {
        self.staging_cursor = 0;
        self.jobs_cursor = 0;
        self.sites.clear();
        self.reset_log_header();
    }

    fn alloc_staging(&mut self, d: &ash::Device, cmd: vk::CommandBuffer, bytes: u64) -> u64 {
        if self.staging_cursor + bytes > self.staging.size {
            use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
            let barrier = [vk::BufferMemoryBarrier2::default()
                .src_stage_mask(S::DRAW_INDIRECT | S::COMPUTE_SHADER)
                .src_access_mask(A::INDIRECT_COMMAND_READ | A::SHADER_STORAGE_READ | crate::gpu::SHADER_WRITES)
                .dst_stage_mask(S::COMPUTE_SHADER)
                .dst_access_mask(A::SHADER_STORAGE_WRITE)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(self.staging.handle)
                .offset(0)
                .size(vk::WHOLE_SIZE)];
            unsafe {
                d.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().buffer_memory_barriers(&barrier),
                );
            }
            self.staging_cursor = 0;
        }
        let off = self.staging_cursor;
        self.staging_cursor += bytes;
        off
    }

    fn alloc_jobs(&mut self, d: &ash::Device, cmd: vk::CommandBuffer, bytes: u64) -> u64 {
        if self.jobs_cursor + bytes > self.jobs.size {
            use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
            let barrier = [vk::BufferMemoryBarrier2::default()
                .src_stage_mask(S::COMPUTE_SHADER | S::TRANSFER)
                .src_access_mask(A::SHADER_STORAGE_READ | A::TRANSFER_WRITE)
                .dst_stage_mask(S::TRANSFER)
                .dst_access_mask(A::TRANSFER_WRITE)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(self.jobs.handle)
                .offset(0)
                .size(vk::WHOLE_SIZE)];
            unsafe {
                d.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().buffer_memory_barriers(&barrier),
                );
            }
            self.jobs_cursor = 0;
        }
        let off = self.jobs_cursor;
        self.jobs_cursor += bytes;
        off
    }

    fn register_site(&mut self, label: &str, args_offset: u64, address: u64, guest: Option<u64>) -> u32 {
        // With the GPU never idle there is no moment to start the list over,
        // so core 2 keeps one site per shader.
        if self.lasting_sites {
            if let Some(&id) = self.site_ids.get(label) {
                return id;
            }
            self.site_ids.insert(label.to_owned(), self.sites.len() as u32);
        }
        let id = self.sites.len() as u32;
        self.sites.push(SiteInfo {
            label: label.to_owned(),
            args_offset,
            address,
            guest,
            replay: None,
            dispatch_trace: None,
        });
        id
    }

    fn print_mesh_reads(&mut self) {
        self.mesh_reads.retain(|(host, label, frame, count, stride)| {
            let Some(base) = host.coherent_address() else { return false };
            let words = unsafe {
                std::slice::from_raw_parts(base.as_ptr().cast::<u32>(), *count as usize * *stride)
            };
            if words[0] == u32::MAX {
                return true;
            }
            let groups: Vec<u32> = words.chunks_exact(*stride).map(|record| record[0]).collect();
            let total: u64 = groups.iter().map(|&g| u64::from(g)).sum();
            let max = groups.iter().copied().max().unwrap_or(0);
            let shown: Vec<u32> = groups.iter().copied().take(24).collect();
            let kind = if *stride == 4 { "indirect mesh" } else { "staged" };
            eprintln!(
                "oldwolf {kind} args trace | frame={frame} shader={label} records={count} total_groups_x={total} max_groups_x={max} groups_x={shown:?}"
            );
            false
        });
    }

    fn flush_logs(&mut self, frame: u64, on_timeout: bool) {
        self.print_mesh_reads();
        let Some(base) = self.log_buf.coherent_address() else {
            return;
        };
        let ptr = base.as_ptr().cast::<u32>();
        let count = unsafe { std::ptr::read_volatile(ptr) };
        if count == 0 {
            return;
        }
        let n_rec = (count as usize).min(MAX_LOG_RECORDS);
        for i in 0..n_rec {
            let rec_ptr = unsafe { ptr.add(4 + i * 8) };
            let site_id = unsafe { std::ptr::read_volatile(rec_ptr) };
            let kind = unsafe { std::ptr::read_volatile(rec_ptr.add(1)) };
            let reason = unsafe { std::ptr::read_volatile(rec_ptr.add(2)) };
            let raw_x = unsafe { std::ptr::read_volatile(rec_ptr.add(3)) };
            let raw_y = unsafe { std::ptr::read_volatile(rec_ptr.add(4)) };
            let raw_z = unsafe { std::ptr::read_volatile(rec_ptr.add(5)) };
            let cap = unsafe { std::ptr::read_volatile(rec_ptr.add(6)) };
            let out_x = unsafe { std::ptr::read_volatile(rec_ptr.add(7)) };

            let site = self.sites.get(site_id as usize);
            let (label, args_off, address, guest) = site
                .map(|s| (s.label.as_str(), s.args_offset, s.address, s.guest))
                .unwrap_or(("<unknown>", 0, 0, None));
            let kind_str = match kind {
                1 => "indirect_compute",
                2 => "cached_mesh",
                3 => "replay_mesh",
                4 => "indirect_draw",
                _ => "unknown",
            };
            let reason_str = match reason {
                1 => "invalid_yz",
                2 => "garbage",
                3 => "clamped_dim",
                4 => "clamped_total",
                5 => "traced",
                6 => "large",
                _ => "other",
            };
            if !on_timeout && kind == 1 && reason == 2 && raw_x != 0
                && let Some(trace) = site.and_then(|site| site.dispatch_trace.as_ref())
            {
                crate::memory_trace::report_indirect_arguments(trace, frame, label, [raw_x, raw_y, raw_z]);
            }
            if kind == 3 && reason == 4 {
                super::mesh::replay::keep_alone(label);
            }
            let key = (kind, label.to_owned(), reason);
            let is_new = self.seen_sites.insert(key);
            self.total_logged += 1;
            let n = self.total_logged;
            static TRACED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            let traced = reason == 5
                && TRACED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 512;
            if on_timeout || is_new || traced || n <= 16 || n.is_power_of_two() {
                let replay = site.and_then(|site| site.replay).map_or_else(String::new, |(copy, here, staged)| {
                    format!(" copy={copy} batch={} lane={:#x} seq={} cut={} staged_by={staged:?}",
                        here.batch, here.lane, here.sequence, here.cut)
                });
                eprintln!(
                    "oldwolf indirect guard | frame={frame} n={n} kind={kind_str} reason={reason_str} site=[{label}] args_address={address:#x} guest={guest:#x?} args_off={args_off:#x} raw=({raw_x},{raw_y},{raw_z}) cap={cap} out_x={out_x}{replay}{}",
                    if on_timeout { " [on-timeout]" } else { "" }
                );
            }
        }
        if count as usize > MAX_LOG_RECORDS {
            eprintln!(
                "oldwolf indirect guard | frame={frame} overflowed_log_records={count} (showing first {MAX_LOG_RECORDS})"
            );
        }
        self.reset_log_header();
        if !self.lasting_sites {
            self.sites.clear();
        }
    }
}

// Logical capacity including generations still referenced by recorded commands.
pub(in crate::direct) static SLOT_BYTES: AtomicU64 = AtomicU64::new(0);
pub(in crate::direct) static COMPACT_PAIRS: AtomicU64 = AtomicU64::new(0);
pub(in crate::direct) static SLOT_PAIRS: AtomicU64 = AtomicU64::new(0);
pub(in crate::direct) static GUARD_FALLBACKS: AtomicU64 = AtomicU64::new(0);

/// Reserve a whole batch before publishing any address. A full buffer is
/// replaced, never wrapped under a command whose consumer may still be pending.
fn replacement(size: u64, cursor: u64, need: u64, limit: u64) -> Option<u64> {
    if need <= size.saturating_sub(cursor) {
        return None;
    }
    let want = cursor.saturating_add(need).min(limit).max(16 << 10);
    Some(want.next_power_of_two().max(need))
}

fn batch_space(count: usize) -> [u64; 2] {
    // Each output survives until its consumer. Jobs are submitted in chunks
    // of at most UPDATE_CHUNK_BYTES, with a barrier on reuse.
    [16 * count as u64, (32 * count as u64).min(JOBS_BYTES)]
}

fn compact_buffer(gpu: &Arc<Gpu>, size: u64, indirect: bool) -> Result<Arc<Buffer>> {
    let usage = if indirect { vk::BufferUsageFlags::INDIRECT_BUFFER } else { vk::BufferUsageFlags::empty() };
    let buffer = Buffer::guard(gpu, size, usage)?;
    if buffer.allocation_kind != crate::gpu::AllocationKind::Guard {
        GUARD_FALLBACKS.fetch_add(1, Ordering::Relaxed);
    }
    Ok(Arc::new(buffer))
}

/// Staging and job memory of one command buffer (core 2). The shared ring of
/// [`Runtime`] starts over with a barrier in the command buffer that wraps
/// it, which says nothing about the ones other recorders write meanwhile.
pub(in crate::direct) struct LocalStaging {
    staging: Arc<Buffer>,
    jobs: Arc<Buffer>,
    staging_cursor: u64,
    jobs_cursor: u64,
    pub(in crate::direct) compact: bool,
    previous: Vec<Arc<Buffer>>,
}

impl LocalStaging {
    fn new(gpu: &Arc<Gpu>, compact: bool, requests: [u64; 2]) -> Result<Self> {
        let (staging, jobs) = if compact {
            let first = |need, limit| replacement(0, 0, need, limit).unwrap_or(16 << 10);
            (
                compact_buffer(gpu, first(requests[0], STAGING_BYTES), true)?,
                compact_buffer(gpu, first(requests[1], JOBS_BYTES), false)?,
            )
        } else {
            (
                Arc::new(Buffer::with_usage(gpu, STAGING_BYTES, Placement::Local, vk::BufferUsageFlags::INDIRECT_BUFFER)?),
                Arc::new(Buffer::new(gpu, JOBS_BYTES, Placement::Local)?),
            )
        };
        SLOT_BYTES.fetch_add(staging.size + jobs.size, Ordering::Relaxed);
        SLOT_PAIRS.fetch_add(1, Ordering::Relaxed);
        if compact {
            COMPACT_PAIRS.fetch_add(1, Ordering::Relaxed);
        }
        Ok(Self { staging, jobs, staging_cursor: 0, jobs_cursor: 0, compact, previous: Vec::new() })
    }

    fn reserve(&mut self, gpu: &Arc<Gpu>, [outputs, jobs]: [u64; 2]) -> Result<()> {
        if let Some(size) = replacement(self.staging.size, self.staging_cursor, outputs, STAGING_BYTES) {
            let next = compact_buffer(gpu, size, true)?;
            self.previous.push(std::mem::replace(&mut self.staging, next));
            SLOT_BYTES.fetch_add(size, Ordering::Relaxed);
            self.staging_cursor = 0;
        }
        if let Some(size) = replacement(self.jobs.size, self.jobs_cursor, jobs, JOBS_BYTES) {
            let next = compact_buffer(gpu, size, false)?;
            self.previous.push(std::mem::replace(&mut self.jobs, next));
            SLOT_BYTES.fetch_add(size, Ordering::Relaxed);
            self.jobs_cursor = 0;
        }
        Ok(())
    }

    // Only called after completion or when the recording was discarded.
    pub(in crate::direct) fn retired(&mut self) {
        for b in self.previous.drain(..) {
            SLOT_BYTES.fetch_sub(b.size, Ordering::Relaxed);
        }
    }

    fn swap(&mut self, rt: &mut Runtime) {
        std::mem::swap(&mut self.staging, &mut rt.staging);
        std::mem::swap(&mut self.jobs, &mut rt.jobs);
        std::mem::swap(&mut self.staging_cursor, &mut rt.staging_cursor);
        std::mem::swap(&mut self.jobs_cursor, &mut rt.jobs_cursor);
    }
}

impl Drop for LocalStaging {
    fn drop(&mut self) {
        self.retired();
        SLOT_BYTES.fetch_sub(self.staging.size + self.jobs.size, Ordering::Relaxed);
        SLOT_PAIRS.fetch_sub(1, Ordering::Relaxed);
        if self.compact {
            COMPACT_PAIRS.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

thread_local! {
    static COMPACT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static LOCAL: std::cell::RefCell<Option<LocalStaging>> = const { std::cell::RefCell::new(None) };
}

/// Until [`take_local`], guarded commands this thread records use `local`.
pub(in crate::direct) fn use_local(gpu: &Arc<Gpu>, cached: Option<LocalStaging>) -> Result<()> {
    let compact = crate::live::on(crate::live::Id::CompactGuards) && enabled();
    let mut local = cached.filter(|pair| pair.compact == compact);
    if let Some(pair) = &mut local {
        pair.staging_cursor = 0;
        pair.jobs_cursor = 0;
    } else if !compact && enabled() {
        local = Some(LocalStaging::new(gpu, false, [0, 0])?);
    }
    LOCAL.with(|slot| *slot.borrow_mut() = local);
    COMPACT.set(compact);
    Ok(())
}

pub(in crate::direct) fn take_local() -> Option<LocalStaging> {
    COMPACT.set(false);
    LOCAL.with(|slot| slot.borrow_mut().take())
}

/// The guard runtime, made on first use, with this thread's own staging in
/// place while it is held.
struct Locked<'a> {
    guard: std::sync::MutexGuard<'a, Option<Runtime>>,
    local: bool,
}

impl<'a> Locked<'a> {
    fn new(device: &'a Device, requests: [u64; 2]) -> Result<Self> {
        // Snapshot the mode for the entire recording. Allocate before taking
        // the shared runtime lock and swap in only a fully prepared pair.
        if COMPACT.get() {
            LOCAL.with_borrow_mut(|slot| -> Result<()> {
                match slot {
                    Some(local) => local.reserve(&device.gpu, requests)?,
                    None => *slot = Some(LocalStaging::new(&device.gpu, true, requests)?),
                }
                Ok(())
            })?;
        }
        let mut guard = device.indirect_guard.lock().unwrap_or_else(|e| e.into_inner());
        let rt = match &mut *guard {
            Some(rt) => rt,
            slot @ None => slot.insert(Runtime::new(&device.gpu)?),
        };
        let local = LOCAL.with(|slot| slot.borrow_mut().as_mut().map(|local| local.swap(rt)).is_some());
        if local && !rt.lasting_sites {
            rt.lasting_sites = true;
            rt.sites.clear();
        }
        Ok(Self { guard, local })
    }
}

impl std::ops::Deref for Locked<'_> {
    type Target = Runtime;
    fn deref(&self) -> &Runtime {
        self.guard.as_ref().expect("indirect guard runtime")
    }
}

impl std::ops::DerefMut for Locked<'_> {
    fn deref_mut(&mut self) -> &mut Runtime {
        self.guard.as_mut().expect("indirect guard runtime")
    }
}

impl Drop for Locked<'_> {
    fn drop(&mut self) {
        if self.local {
            LOCAL.with(|slot| {
                if let (Some(local), Some(rt)) = (slot.borrow_mut().as_mut(), self.guard.as_mut()) {
                    local.swap(rt);
                }
            });
        }
    }
}

fn push_48(addrs: [u64; 3], words: [u32; 6]) -> [u8; 48] {
    let mut out = [0u8; 48];
    for (i, a) in addrs.iter().enumerate() {
        out[i * 8..(i + 1) * 8].copy_from_slice(&a.to_le_bytes());
    }
    for (i, w) in words.iter().enumerate() {
        out[24 + i * 4..24 + (i + 1) * 4].copy_from_slice(&w.to_le_bytes());
    }
    out
}

#[allow(dead_code)]
pub(in crate::direct) fn begin_batch(device: &Device) {
    begin_batch_with_idle(device, true);
}

pub(in crate::direct) fn begin_batch_with_idle(device: &Device, gpu_idle: bool) {
    if !enabled() || !gpu_idle {
        return;
    }
    let mut guard = device.indirect_guard.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(rt) = &mut *guard {
        rt.begin_batch();
    }
}

pub(in crate::direct) fn flush_logs(device: &Device, frame: u64, on_timeout: bool) {
    super::octa_diag::flush();
    super::value_diag::flush();
    super::net_diag::flush();
    if !enabled() {
        return;
    }
    let mut guard = device.indirect_guard.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(rt) = &mut *guard {
        rt.flush_logs(frame, on_timeout);
    }
}

/// Register a replay indirect draw site and return `(log_buf_address, site_id)`.
pub(in crate::direct) fn register_replay_site(
    device: &Device,
    label: &str,
    source: super::indirect::ArgumentSource,
    submission: super::indirect::Submission,
    staging: Option<super::indirect::Submission>,
) -> Result<(u64, u32)> {
    let mut guard = Locked::new(device, [0, 0])?;
    let rt = &mut *guard;
    let site_id = rt.register_site(label, source.offset, source.address, source.guest);
    rt.sites[site_id as usize].replay = Some((source.copy, submission, staging));
    Ok((rt.log_buf.address, site_id))
}

/// Guard a single indirect compute dispatch (`vkCmdDispatchIndirect`).
/// Returns `(staging_buffer, staging_offset)` to pass to `cmd_dispatch_indirect`.
pub(in crate::direct) unsafe fn record_indirect_dispatch(
    device: &Device,
    d: &ash::Device,
    cmd: vk::CommandBuffer,
    inputs: &super::indirect::Inputs,
    args_offset: u64,
    label: &str,
    halve_x: bool,
) -> Result<(Arc<Buffer>, u64)> {
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    let src_addr = inputs.raw_source()?;
    let guest = crate::copy_backing::cpu_address(inputs.arguments.backing.copy_id)
        .and_then(|at| at.checked_add(inputs.arguments.offset));
    let mut guard = Locked::new(device, [16, 0])?;
    let rt = &mut *guard;
    let cfg = config();
    let limits = &device.gpu.properties.limits.max_compute_work_group_count;
    let max_x = cfg.max_dispatch_dim.min(limits[0]);
    let max_y = cfg.max_dispatch_dim.min(limits[1]);
    let max_z = cfg.max_dispatch_dim.min(limits[2]);
    let max_total = cfg.max_dispatch_total;

    let out_off = rt.alloc_staging(d, cmd, 16);
    let site_id = rt.register_site(label, args_offset, src_addr, guest);
    rt.sites[site_id as usize].dispatch_trace =
        crate::memory_trace::capture_indirect_arguments(label, guest, inputs.arguments.backing.copy_id);
    let flags = u32::from(traced_site(label)) | (u32::from(halve_x) << 1);
    let push = push_48(
        [src_addr, rt.staging.address + out_off, rt.log_buf.address],
        [max_x, max_y, max_z, max_total, site_id, flags],
    );

    unsafe {
        emit_sync_barrier(d, cmd);
        d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, rt.dispatch_pipeline);
        d.cmd_push_constants(cmd, rt.layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
        d.cmd_dispatch(cmd, 1, 1, 1);
        emit_post_dispatch_guard_barrier(d, cmd);
    }
    Ok((rt.staging.clone(), out_off))
}

unsafe fn emit_post_dispatch_guard_barrier(
    d: &ash::Device,
    cmd: vk::CommandBuffer,
) {
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    let (src_acc, dst_acc) = if sync_enabled() {
        (
            A::SHADER_STORAGE_WRITE | A::MEMORY_WRITE,
            A::INDIRECT_COMMAND_READ | A::SHADER_STORAGE_READ | A::MEMORY_READ,
        )
    } else {
        (
            crate::gpu::SHADER_WRITES,
            A::INDIRECT_COMMAND_READ | A::SHADER_STORAGE_READ,
        )
    };
    let post = [vk::MemoryBarrier2::default()
        .src_stage_mask(S::COMPUTE_SHADER)
        .src_access_mask(src_acc)
        .dst_stage_mask(S::DRAW_INDIRECT | S::COMPUTE_SHADER)
        .dst_access_mask(dst_acc)];
    unsafe {
        d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&post));
    }
}

/// Guard a batch of independent single-indirect compute dispatches in one parallel
/// compute pass (`[numthreads(64,1,1)]`). Each entry in `items` is
/// `(src_addr, guest, copy_id, args_offset, label, halve_x)`.
/// Returns `(staging_buffer, base_offset)` where item `i` is at `base_offset + i * 16`.
pub(in crate::direct) unsafe fn record_indirect_dispatch_batch(
    device: &Device,
    d: &ash::Device,
    cmd: vk::CommandBuffer,
    items: &[(u64, Option<u64>, u64, u64, &str, bool)],
) -> Result<(Arc<Buffer>, u64)> {
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    let mut guard = Locked::new(device, batch_space(items.len()))?;
    let rt = &mut *guard;
    let staging = rt.staging.clone();
    if items.is_empty() {
        return Ok((staging, 0));
    }
    let pipeline = match rt.dispatch_batch_pipeline {
        Some(p) => p,
        None => {
            let p = create_pipeline(d, rt.layout, GUARD_DISPATCH_BATCH_SPV, c"guard_dispatch_batch")?;
            rt.dispatch_batch_pipeline = Some(p);
            p
        }
    };
    let cfg = config();
    let limits = &device.gpu.properties.limits.max_compute_work_group_count;
    let max_x = cfg.max_dispatch_dim.min(limits[0]);
    let max_y = cfg.max_dispatch_dim.min(limits[1]);
    let max_z = cfg.max_dispatch_dim.min(limits[2]);
    let max_total = cfg.max_dispatch_total;

    let staging_bytes = (items.len() as u64) * 16;
    let staging_base = rt.alloc_staging(d, cmd, staging_bytes);
    let mut all_job_bytes = Vec::with_capacity(items.len() * 32);
    for (i, &(src_addr, guest, copy_id, args_offset, label, halve_x)) in items.iter().enumerate() {
        let out_off = staging_base + (i as u64) * 16;
        let site_id = rt.register_site(label, args_offset, src_addr, guest);
        rt.sites[site_id as usize].dispatch_trace =
            crate::memory_trace::capture_indirect_arguments(label, guest, copy_id);
        all_job_bytes.extend_from_slice(&src_addr.to_le_bytes());
        all_job_bytes.extend_from_slice(&(rt.staging.address + out_off).to_le_bytes());
        all_job_bytes.extend_from_slice(&site_id.to_le_bytes());
        all_job_bytes.extend_from_slice(&u32::from(traced_site(label)).to_le_bytes());
        all_job_bytes.extend_from_slice(&u64::from(halve_x).to_le_bytes());
    }

    unsafe { emit_sync_barrier(d, cmd) };
    let max_chunk_jobs = (UPDATE_CHUNK_BYTES / 32).min((rt.jobs.size as usize) / 32).max(1);
    let mut job_start = 0usize;
    while job_start < items.len() {
        let chunk_count = (items.len() - job_start).min(max_chunk_jobs);
        let byte_start = job_start * 32;
        let byte_len = chunk_count * 32;
        let jobs_off = rt.alloc_jobs(d, cmd, byte_len as u64);
        let push = push_48(
            [rt.jobs.address + jobs_off, rt.log_buf.address, 0],
            [chunk_count as u32, max_x, max_y, max_z, max_total, 0],
        );
        unsafe {
            d.cmd_update_buffer(
                cmd,
                rt.jobs.handle,
                jobs_off,
                &all_job_bytes[byte_start..byte_start + byte_len],
            );
            let pre = [vk::BufferMemoryBarrier2::default()
                .src_stage_mask(S::TRANSFER)
                .src_access_mask(A::TRANSFER_WRITE)
                .dst_stage_mask(S::COMPUTE_SHADER)
                .dst_access_mask(A::SHADER_STORAGE_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(rt.jobs.handle)
                .offset(jobs_off)
                .size(byte_len as u64)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().buffer_memory_barriers(&pre));
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
            d.cmd_push_constants(cmd, rt.layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
            d.cmd_dispatch(cmd, (chunk_count as u32).div_ceil(64), 1, 1);
        }
        job_start += chunk_count;
    }
    unsafe { emit_post_dispatch_guard_barrier(d, cmd) };
    Ok((staging, staging_base))
}

/// The sanitized stream has a 32-byte Vulkan stride. Counted calls snapshot
/// the count before any generated work can modify the source buffers.
pub(super) const COMMAND_STRIDE: u32 = 32;

/// `fences`: of a row of calls with nothing between them only the first needs
/// the barrier before and the last the one behind; each writes its own place.
pub(super) unsafe fn record_commands(
    device: &Device, d: &ash::Device, cmd: vk::CommandBuffer,
    batch: &super::indirect::Batch, inputs: &super::indirect::Inputs,
    draw_limits: [u32; 2], label: &str, fences: [bool; 2],
) -> Result<(Arc<Buffer>, u64)> {
    use crate::signature::IndirectKind;
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    let bytes = u64::from(batch.max) * u64::from(COMMAND_STRIDE);
    let local = batch.kind != IndirectKind::Mesh && bytes <= STAGING_BYTES;
    let mut guard = Locked::new(device, [if local { bytes } else { 0 }, 0])?;
    let rt = &mut *guard;
    let pipeline = match rt.commands_pipeline {
        Some(pipeline) => pipeline,
        None => {
            let pipeline = create_pipeline(d, rt.layout,
                include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_indirect_guard_commands.spv")),
                c"guard_commands")?;
            rt.commands_pipeline = Some(pipeline);
            pipeline
        }
    };
    let (staging, offset) = if local {
        let offset = rt.alloc_staging(d, cmd, bytes);
        (rt.staging.clone(), offset)
    } else {
        (Arc::new(Buffer::with_usage(&device.gpu, bytes, Placement::Local,
            vk::BufferUsageFlags::INDIRECT_BUFFER)?), 0)
    };
    let cfg = config();
    let [a, b, c, e] = match batch.kind {
        IndirectKind::Dispatch => {
            let [x, y, z] = device.gpu.properties.limits.max_compute_work_group_count;
            [x.min(cfg.max_dispatch_dim), y.min(cfg.max_dispatch_dim), z.min(cfg.max_dispatch_dim), cfg.max_dispatch_total]
        }
        IndirectKind::Mesh => [draw_limits[0].max(cfg.max_mesh_groups), u32::from(mesh_x_only()), 0, 0],
        _ => [draw_limits[0], draw_limits[1], u32::from(device.gpu.draw_indirect_first_instance), 0],
    };
    let source = inputs.raw_source()?;
    let log = if cfg.enabled { rt.log_buf.address } else { 0 };
    let site = if cfg.enabled { rt.register_site(label, batch.offset, source, None) } else { 0 };
    let mut push = [0; PUSH_BYTES as usize];
    push[..48].copy_from_slice(&push_48(
        [source, staging.address + offset, inputs.count_address()],
        [batch.stride | batch.kind as u32, batch.max, a, b, c, e],
    ));
    push[48..56].copy_from_slice(&log.to_le_bytes());
    push[56..60].copy_from_slice(&site.to_le_bytes());
    push[60..].copy_from_slice(&if cfg.enabled { cfg.max_draw_verts } else { u32::MAX }.to_le_bytes());
    let groups = batch.max.div_ceil(64);
    unsafe {
        if fences[0] {
            emit_sync_barrier(d, cmd);
        }
        d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
        d.cmd_push_constants(cmd, rt.layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
        d.cmd_dispatch(cmd, groups.min(65535), groups.div_ceil(65535), 1);
        if !fences[1] {
            return Ok((staging, offset));
        }
        let (src_acc, dst_acc) = if sync_enabled() {
            (
                A::SHADER_STORAGE_WRITE | A::MEMORY_WRITE,
                A::INDIRECT_COMMAND_READ | A::SHADER_STORAGE_READ | A::MEMORY_READ,
            )
        } else {
            (
                crate::gpu::SHADER_WRITES,
                A::INDIRECT_COMMAND_READ | A::SHADER_STORAGE_READ,
            )
        };
        let post = [vk::MemoryBarrier2::default()
            .src_stage_mask(S::COMPUTE_SHADER)
            .src_access_mask(src_acc)
            .dst_stage_mask(S::DRAW_INDIRECT | S::COMPUTE_SHADER)
            .dst_access_mask(dst_acc)];
        d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&post));
    }
    Ok((staging, offset))
}

/// Guard a batch of cached mesh indirect draw counts in one single-thread compute pass.
/// Each entry in `items` is `(src_addr, cap, args_offset, label)`.
/// Returns `(staging_buffer, offsets)` where `offsets[i]` is the 16-byte slot in `staging_buffer`.
pub(in crate::direct) unsafe fn record_mesh_count_batch(
    device: &Device,
    d: &ash::Device,
    cmd: vk::CommandBuffer,
    items: &[(u64, u32, u64, &str)],
) -> Result<(Arc<Buffer>, Vec<u64>)> {
    let mut guard = Locked::new(device, batch_space(items.len()))?;
    let lanes = crate::live::on(crate::live::Id::MeshCountLanes);
    let offsets = unsafe { guard.mesh_counts(d, cmd, items, lanes)? };
    Ok((guard.staging.clone(), offsets))
}

impl Runtime {
    /// `lanes`: a lane for each count, not one lane for all.
    unsafe fn mesh_counts(
        &mut self,
        d: &ash::Device,
        cmd: vk::CommandBuffer,
        items: &[(u64, u32, u64, &str)],
        lanes: bool,
    ) -> Result<Vec<u64>> {
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    let rt = self;
    if items.is_empty() {
        return Ok(Vec::new());
    }
    let pipeline = match (lanes, rt.mesh_lanes_pipeline) {
        (false, _) => rt.mesh_batch_pipeline,
        (true, Some(pipeline)) => pipeline,
        (true, None) => {
            *rt.mesh_lanes_pipeline.insert(create_pipeline(d, rt.layout, GUARD_MESH_LANES_SPV, c"guard_mesh_lanes")?)
        }
    };
    let mut offsets = Vec::with_capacity(items.len());
    let mut all_job_bytes = Vec::with_capacity(items.len() * 32);
    let mut last: Option<(&str, u32)> = None;
    for &(src_addr, cap, args_offset, label) in items {
        let out_off = rt.alloc_staging(d, cmd, 16);
        let site_id = match last {
            // Draws of one program follow each other.
            Some((known, id)) if rt.lasting_sites && std::ptr::eq(known, label) => id,
            _ => rt.register_site(label, args_offset, src_addr, None),
        };
        last = Some((label, site_id));
        offsets.push(out_off);
        all_job_bytes.extend_from_slice(&src_addr.to_le_bytes());
        all_job_bytes.extend_from_slice(&(rt.staging.address + out_off).to_le_bytes());
        all_job_bytes.extend_from_slice(&cap.to_le_bytes());
        all_job_bytes.extend_from_slice(&site_id.to_le_bytes());
        all_job_bytes.extend_from_slice(&u64::from(mesh_x_only()).to_le_bytes());
    }

    // Process in chunks that fit within `jobs` buffer and `vkCmdUpdateBuffer` 64 KiB limit.
    let max_chunk_jobs = (UPDATE_CHUNK_BYTES / 32).min((rt.jobs.size as usize) / 32).max(1);
    let mut job_start = 0usize;
    while job_start < items.len() {
        let chunk_count = (items.len() - job_start).min(max_chunk_jobs);
        let byte_start = job_start * 32;
        let byte_len = chunk_count * 32;
        let jobs_off = rt.alloc_jobs(d, cmd, byte_len as u64);
        let push = push_48(
            [rt.jobs.address + jobs_off, rt.log_buf.address, 0],
            [chunk_count as u32, 0, 0, 0, 0, 0],
        );
        unsafe {
            d.cmd_update_buffer(
                cmd,
                rt.jobs.handle,
                jobs_off,
                &all_job_bytes[byte_start..byte_start + byte_len],
            );
            let pre = [vk::BufferMemoryBarrier2::default()
                .src_stage_mask(S::TRANSFER)
                .src_access_mask(A::TRANSFER_WRITE)
                .dst_stage_mask(S::COMPUTE_SHADER)
                .dst_access_mask(A::SHADER_STORAGE_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(rt.jobs.handle)
                .offset(jobs_off)
                .size(byte_len as u64)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().buffer_memory_barriers(&pre));
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
            d.cmd_push_constants(cmd, rt.layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
            d.cmd_dispatch(cmd, if lanes { chunk_count.div_ceil(64) as u32 } else { 1 }, 1, 1);
        }
        job_start += chunk_count;
    }

    let (src_acc, dst_acc) = if sync_enabled() {
        (
            A::SHADER_STORAGE_WRITE | A::MEMORY_WRITE,
            A::SHADER_STORAGE_READ | A::INDIRECT_COMMAND_READ | A::MEMORY_READ,
        )
    } else {
        (
            crate::gpu::SHADER_WRITES,
            A::SHADER_STORAGE_READ | A::INDIRECT_COMMAND_READ,
        )
    };
    let post = [vk::MemoryBarrier2::default()
        .src_stage_mask(S::COMPUTE_SHADER)
        .src_access_mask(src_acc)
        .dst_stage_mask(S::COMPUTE_SHADER | S::DRAW_INDIRECT)
        .dst_access_mask(dst_acc)];
    unsafe {
        d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&post));
    }
    Ok(offsets)
    }
}

/// Bytes of one upload of [`upload_jobs`].
pub(in crate::direct) const JOB_UPLOAD_BYTES: usize = UPDATE_CHUNK_BYTES;

/// Puts `bytes` (at most [`JOB_UPLOAD_BYTES`]) where a compute shader reads
/// them: the address, valid for the dispatch recorded next.
pub(in crate::direct) unsafe fn upload_jobs(device: &Device, d: &ash::Device, cmd: vk::CommandBuffer, bytes: &[u8]) -> Result<u64> {
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    let mut rt = Locked::new(device, [0, bytes.len() as u64])?;
    let offset = rt.alloc_jobs(d, cmd, bytes.len() as u64);
    let written = [vk::BufferMemoryBarrier2::default()
        .src_stage_mask(S::TRANSFER)
        .src_access_mask(A::TRANSFER_WRITE)
        .dst_stage_mask(S::COMPUTE_SHADER)
        .dst_access_mask(A::SHADER_STORAGE_READ)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .buffer(rt.jobs.handle)
        .offset(offset)
        .size(bytes.len() as u64)];
    unsafe {
        d.cmd_update_buffer(cmd, rt.jobs.handle, offset, bytes);
        d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().buffer_memory_barriers(&written));
    }
    Ok(rt.jobs.address + offset)
}

// ---- CPU-side global clamping for direct dispatches, direct draws, and meshlet counts ----

fn log_cpu_clamp(kind: &str, reason: &str, label: &str, raw: [u32; 3], cap: u32, out: [u32; 3]) {
    static COUNT: AtomicU64 = AtomicU64::new(0);
    let n = COUNT.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 16 || n.is_power_of_two() {
        eprintln!(
            "oldwolf indirect guard | n={n} kind={kind} reason={reason} site=[{label}] raw=({},{},{}) cap={cap} out=({},{},{})",
            raw[0], raw[1], raw[2], out[0], out[1], out[2]
        );
    }
}

pub(in crate::direct) fn clamp_direct_dispatch(gpu: &Gpu, dims: [u32; 3], label: &str) -> [u32; 3] {
    if !enabled() {
        return dims;
    }
    let [x, y, z] = dims;
    if x == 0 || y == 0 || z == 0 {
        return [0, 0, 0];
    }
    let cfg = config();
    if x >= cfg.garbage_threshold || y >= cfg.garbage_threshold || z >= cfg.garbage_threshold {
        log_cpu_clamp("direct_compute", "garbage", label, dims, cfg.max_dispatch_total, [0, 0, 0]);
        return [0, 0, 0];
    }
    let limits = &gpu.properties.limits.max_compute_work_group_count;
    let mx = cfg.max_dispatch_dim.min(limits[0]).max(1);
    let my = cfg.max_dispatch_dim.min(limits[1]).max(1);
    let mz = cfg.max_dispatch_dim.min(limits[2]).max(1);
    let mut ox = x.min(mx);
    let mut oy = y.min(my);
    let mut oz = z.min(mz);
    let mut reason = if ox != x || oy != y || oz != z {
        Some("clamped_dim")
    } else {
        None
    };
    let max_total = u64::from(cfg.max_dispatch_total.max(1));
    let xy = u64::from(ox) * u64::from(oy);
    if xy * u64::from(oz) > max_total {
        if xy > max_total {
            oz = 1;
            if u64::from(ox) > max_total {
                ox = max_total as u32;
                oy = 1;
            } else {
                oy = (max_total / u64::from(ox)).max(1) as u32;
            }
        } else {
            oz = (max_total / xy.max(1)).max(1) as u32;
        }
        reason = Some("clamped_total");
    }
    if let Some(reason) = reason {
        log_cpu_clamp("direct_compute", reason, label, dims, cfg.max_dispatch_total, [ox, oy, oz]);
    }
    [ox, oy, oz]
}

pub(in crate::direct) fn clamp_direct_mesh_groups(groups: u32, label: &str) -> u32 {
    if !enabled() || groups == 0 {
        return groups;
    }
    let cfg = config();
    if groups >= cfg.garbage_threshold {
        log_cpu_clamp("direct_mesh", "garbage", label, [groups, 1, 1], cfg.max_mesh_groups, [0, 1, 1]);
        return 0;
    }
    if groups > cfg.max_mesh_groups {
        log_cpu_clamp(
            "direct_mesh",
            "clamped_dim",
            label,
            [groups, 1, 1],
            cfg.max_mesh_groups,
            [cfg.max_mesh_groups, 1, 1],
        );
        return cfg.max_mesh_groups;
    }
    groups
}

pub(in crate::direct) fn clamp_topology_meshlets(meshlets: u32, label: &str) -> u32 {
    if !enabled() || meshlets == 0 {
        return meshlets;
    }
    let cap = max_mesh_groups();
    if meshlets > cap {
        log_cpu_clamp("mesh_topology", "clamped_dim", label, [meshlets, 1, 1], cap, [cap, 1, 1]);
        return cap;
    }
    meshlets
}

pub(in crate::direct) fn clamp_direct_draw(count: u32, instances: u32, label: &str) -> (u32, u32) {
    if !enabled() || count == 0 || instances == 0 {
        return (count, instances);
    }
    let cfg = config();
    if instances >= cfg.garbage_threshold || count >= 0x4000_0000 {
        log_cpu_clamp(
            "direct_draw",
            "garbage",
            label,
            [count, instances, 1],
            cfg.max_direct_verts,
            [0, 0, 1],
        );
        return (0, 0);
    }
    let oc = count.min(cfg.max_direct_verts);
    let oi = instances.min(cfg.max_direct_instances);
    if oc != count || oi != instances {
        log_cpu_clamp(
            "direct_draw",
            "clamped_dim",
            label,
            [count, instances, 1],
            cfg.max_direct_verts,
            [oc, oi, 1],
        );
    }
    (oc, oi)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        direct::{BufferView, indirect::Inputs},
        record::{BufferSpan, Packet, Recording},
    };

    /// The parallel kernel writes for every job what the one-job kernel writes.
    #[test]
    fn gpu_batched_dispatch_guard_matches_the_single_one() {
        const N: usize = 300;
        let gpu = Gpu::open().expect("Vulkan GPU required");
        let rt = Runtime::new(&gpu).expect("create indirect guard runtime");
        let d = &gpu.device;
        let batch = create_pipeline(d, rt.layout, GUARD_DISPATCH_BATCH_SPV, c"guard_dispatch_batch").unwrap();
        let guest = Buffer::new(&gpu, 8192, Placement::Mapped).unwrap();
        let jobs = Buffer::new(&gpu, 16384, Placement::Mapped).unwrap();
        let out = Buffer::new(&gpu, 16384, Placement::Mapped).unwrap();
        let dims = [0u32, 1, 2, 64, 500, 2000, 65_535, 65_536, 999_999, 0x3380_0000, u32::MAX];
        let mut x = 0x9e37_79b9u32;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            dims[x as usize % dims.len()]
        };
        unsafe {
            let g = guest.coherent_address().unwrap().as_ptr().cast::<u32>();
            let j = jobs.coherent_address().unwrap().as_ptr().cast::<u64>();
            out.coherent_address().unwrap().as_ptr().cast::<u8>().write_bytes(0xcd, 16384);
            for i in 0..N {
                for k in 0..3 {
                    g.add(i * 4 + k).write(next());
                }
                j.add(i * 4).write(guest.address + i as u64 * 16);
                j.add(i * 4 + 1).write(out.address + 8192 + i as u64 * 16);
                j.add(i * 4 + 2).write((i % 60) as u64);
                j.add(i * 4 + 3).write(0);
            }
            let pool = d
                .create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family), None)
                .unwrap();
            let cmd = d
                .allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1))
                .unwrap()[0];
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap();
            let caps = [65_535u32, 65_535, 65_535, 262_144];
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, rt.dispatch_pipeline);
            for i in 0..N as u64 {
                let push = push_48(
                    [guest.address + i * 16, out.address + i * 16, 0],
                    [caps[0], caps[1], caps[2], caps[3], i as u32 % 60, 0],
                );
                d.cmd_push_constants(cmd, rt.layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
                d.cmd_dispatch(cmd, 1, 1, 1);
            }
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, batch);
            let push = push_48([jobs.address, 0, 0], [N as u32, caps[0], caps[1], caps[2], caps[3], 0]);
            d.cmd_push_constants(cmd, rt.layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
            d.cmd_dispatch(cmd, (N as u32).div_ceil(64), 1, 1);
            let done = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&done));
            d.end_command_buffer(cmd).unwrap();
            let cmds = [cmd];
            d.queue_submit(gpu.queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], fence).unwrap();
            d.wait_for_fences(&[fence], true, 5_000_000_000).unwrap();
            let o = out.coherent_address().unwrap().as_ptr().cast::<[u32; 4]>();
            let mut kept = 0;
            for i in 0..N {
                let (one, many) = (o.add(i).read(), o.add(512 + i).read());
                assert_eq!(one[..3], many[..3], "job {i}: args {:?}", g.add(i * 4).cast::<[u32; 3]>().read());
                assert_ne!(many[0], 0xcdcd_cdcd, "job {i} not written");
                kept += usize::from(many[0] != 0);
            }
            assert!(kept > 20 && kept < N, "{kept} of {N} dispatch something");
            d.destroy_fence(fence, None);
            d.destroy_command_pool(pool, None);
            d.destroy_pipeline(batch, None);
        }
    }

    #[test]
    fn gpu_global_indirect_guard_clamps_garbage_and_logs() {
        let gpu = Gpu::open().expect("Vulkan GPU required");
        let mut rt = Runtime::new(&gpu).expect("create indirect guard runtime");
        let d = &gpu.device;

        // Guest indirect args:
        //   slot 0: garbage (0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF) -> (0, 1, 1) + reason=2
        //   slot 1: invalid yz (500, 0, 0) -> dispatch=(0,1,1) no-log; mesh=0 + reason=1
        //   slot 2: oversized (999999, 1, 1) -> clamped to cap + reason=3
        //   slot 3: valid (64, 1, 1) -> unchanged (64, 1, 1), no log
        //   slot 4: total overflow (2000, 2000, 1) -> clamped_total + reason=4
        let upload = Buffer::new(&gpu, 256, Placement::Mapped).unwrap();
        let guest = Arc::new(Buffer::new(&gpu, 256, Placement::Local).unwrap());
        let readback = Buffer::new(&gpu, 256, Placement::Mapped).unwrap();
        // Keep the three world records at their original relative offsets in
        // a separate region. They came from different title buffers.
        let cases: [(u64, [u32; 3]); 8] = [
            (0, [0xFFFF_FFFF, 0xFFFF_FFFF, 0xFFFF_FFFF]),
            (16, [500, 0, 0]),
            (32, [999_999, 1, 1]),
            (48, [64, 1, 1]),
            (64, [2000, 2000, 1]),
            (128 + 0x60, [50_004, 0x3380_0000, 0x3380_0000]),
            (128 + 0x40, [1188, 0x3380_0000, 0x3380_0000]),
            (128, [6084, 0x3380_0000, 0x3380_0000]),
        ];
        let mut payload = [0u32; 64];
        for &(offset, words) in &cases {
            let start = offset as usize / size_of::<u32>();
            payload[start..start + words.len()].copy_from_slice(&words);
        }
        unsafe {
            std::ptr::copy_nonoverlapping(
                payload.as_ptr(),
                upload.coherent_address().unwrap().as_ptr().cast::<u32>(),
                payload.len(),
            );
        }

        let pool = unsafe {
            d.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(gpu.family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
        }
        .unwrap();
        let cmd = unsafe {
            d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .unwrap()[0];
        let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) }.unwrap();

        rt.begin_batch();
        unsafe {
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .unwrap();

            let mut recording = Recording::new(
                d, cmd, vk::PipelineLayout::null(), vk::Pipeline::null(), vk::QueryPool::null(),
            );
            let source = BufferSpan::new(&upload, 0, upload.size).unwrap();
            let destination = BufferSpan::new(&guest, 0, guest.size).unwrap();
            recording.record(&[Packet::HostWrite(source), Packet::Copy { source, destination }]).unwrap();

            for (i, case_idx) in [0usize, 2, 3, 4, 5, 6, 7].into_iter().enumerate() {
                let inputs = Inputs {
                    arguments: BufferView {
                        backing: guest.clone(),
                        offset: cases[case_idx].0,
                        size: 12,
                    },
                    count: None,
                };
                inputs.reads(&mut recording, true).unwrap();
                let out_off = (i as u64) * 16;
                let push = push_48(
                    [
                        inputs.raw_source().unwrap(),
                        rt.staging.address + out_off,
                        rt.log_buf.address,
                    ],
                    [65_535, 65_535, 65_535, 262_144, case_idx as u32, 0],
                );
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, rt.dispatch_pipeline);
                d.cmd_push_constants(cmd, rt.layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
                d.cmd_dispatch(cmd, 1, 1, 1);
                emit_sync_barrier(d, cmd);
            }

            // 2. Test guard_mesh_batch on cases 0, 1, 2, 3 (cap = 4096), then the (500, 0, 0)
            //    record and a garbage Y/Z record with X-only launches accepted.
            let mut job_bytes = Vec::new();
            for (i, &(case_idx, x_only)) in [(0usize, 0u64), (1, 0), (2, 0), (3, 0), (1, 1), (6, 1)].iter().enumerate() {
                let out_off = ((7 + i) as u64) * 16;
                let span = BufferSpan::new(&guest, cases[case_idx].0, 12).unwrap();
                recording.graphics_read(
                    span, vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_STORAGE_READ,
                );
                job_bytes.extend_from_slice(&span.address().to_le_bytes());
                job_bytes.extend_from_slice(&(rt.staging.address + out_off).to_le_bytes());
                job_bytes.extend_from_slice(&4096u32.to_le_bytes());
                job_bytes.extend_from_slice(&((10 + case_idx) as u32).to_le_bytes());
                job_bytes.extend_from_slice(&x_only.to_le_bytes());
            }
            recording.flush_graphics_reads();
            d.cmd_update_buffer(cmd, rt.jobs.handle, 0, &job_bytes);
            let pre = [vk::BufferMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(rt.jobs.handle)
                .offset(0)
                .size(job_bytes.len() as u64)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().buffer_memory_barriers(&pre));
            let mesh_push = push_48([rt.jobs.address, rt.log_buf.address, 0], [6, 0, 0, 0, 0, 0]);
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, rt.mesh_batch_pipeline);
            d.cmd_push_constants(cmd, rt.layout, vk::ShaderStageFlags::COMPUTE, 0, &mesh_push);
            d.cmd_dispatch(cmd, 1, 1, 1);

            let copy_barrier = [vk::BufferMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(crate::gpu::SHADER_WRITES)
                .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(rt.staging.handle)
                .offset(0)
                .size(208)];
            d.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().buffer_memory_barriers(&copy_barrier),
            );
            d.cmd_copy_buffer(
                cmd,
                rt.staging.handle,
                readback.handle,
                &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: 208 }],
            );
            d.end_command_buffer(cmd).unwrap();

            let cbs = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            d.queue_submit2(
                gpu.queue,
                &[vk::SubmitInfo2::default().command_buffer_infos(&cbs)],
                fence,
            )
            .unwrap();
            d.wait_for_fences(&[fence], true, 5_000_000_000).unwrap();
            d.destroy_fence(fence, None);
            d.destroy_command_pool(pool, None);
        }

        let mut out = [[0u32; 4]; 13];
        unsafe {
            std::ptr::copy_nonoverlapping(
                readback.coherent_address().unwrap().as_ptr().cast::<u32>(),
                out.as_mut_ptr().cast::<u32>(),
                out.len() * 4,
            );
        }
        // Dispatch results:
        assert_eq!([out[0][0], out[0][1], out[0][2]], [0, 1, 1], "garbage dispatch zeroed");
        assert_eq!([out[1][0], out[1][1], out[1][2]], [65_535, 1, 1], "oversized dispatch clamped");
        assert_eq!([out[2][0], out[2][1], out[2][2]], [64, 1, 1], "valid dispatch unchanged");
        assert!(
            u64::from(out[3][0]) * u64::from(out[3][1]) * u64::from(out[3][2]) <= 262_144,
            "total overflow clamped: {:?}",
            out[3]
        );
        // Mesh batch results:
        assert_eq!(out[7][0], 0, "garbage mesh count zeroed");
        assert_eq!(out[8][0], 0, "invalid yz mesh count zeroed");
        assert_eq!(out[9][0], 4096, "oversized mesh count clamped");
        assert_eq!(out[10][0], 64, "valid mesh count unchanged");
        assert_eq!(out[11][0], 500, "console X-only mesh launch kept");
        assert_eq!(out[12][0], 0, "garbage Y/Z stays rejected");

        // Six rejected/clamped dispatches and four rejected/clamped mesh counts.
        let log_ptr = rt.log_buf.coherent_address().unwrap().as_ptr().cast::<u32>();
        let logged_count = unsafe { std::ptr::read_volatile(log_ptr) };
        assert_eq!(logged_count, 10, "expected 10 bad records logged");
        // First record: dispatch garbage (kind=1, reason=2, raw_x=0xFFFFFFFF, out_x=0)
        let r0 = unsafe { std::slice::from_raw_parts(log_ptr.add(4), 8) };
        assert_eq!(r0[1], 1);
        assert_eq!(r0[2], 2);
        assert_eq!(r0[3], 0xFFFF_FFFF);
        assert_eq!(r0[7], 0);
        for (i, &(_, words)) in cases[5..].iter().enumerate() {
            assert_eq!(&out[4 + i][..3], &[0, 1, 1], "world dispatch neutralized");
            let record = unsafe { std::slice::from_raw_parts(log_ptr.add(4 + (3 + i) * 8), 8) };
            assert_eq!(&record[..6], &[(5 + i) as u32, 1, 2, words[0], words[1], words[2]]);
            assert_eq!(record[7], 0);
        }
        let mesh_logs = unsafe { std::slice::from_raw_parts(log_ptr.add(4 + 6 * 8), 3 * 8) };
        let invalid_mesh = mesh_logs.chunks_exact(8).find(|record| record[0] == 11).unwrap();
        assert_eq!(&invalid_mesh[1..6], &[2, 1, 500, 0, 0]);
        assert_eq!(invalid_mesh[7], 0);
    }

    #[test]
    fn gpu_mesh_counts_in_lanes_are_those_of_the_loop() {
        use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
        const DRAWS: usize = 958;
        let gpu = Gpu::open().expect("Vulkan GPU required");
        let mut rt = Runtime::new(&gpu).expect("create indirect guard runtime");
        let d = &gpu.device;
        let guest = Buffer::new(&gpu, DRAWS as u64 * 16, Placement::Mapped).unwrap();
        let readback = Buffer::new(&gpu, DRAWS as u64 * 16, Placement::Mapped).unwrap();
        let words = guest.coherent_address().unwrap().as_ptr().cast::<[u32; 4]>();
        for i in 0..DRAWS {
            let groups = match i % 7 {
                0 => [0, 1, 1, 0],
                1 if i % 5 == 0 => [0xffff_ffff, 1, 1, 0],
                2 if i % 5 == 0 => [500, 0, 0, 0],
                3 => [100 + i as u32, 1, 1, 0],
                _ => [1 + i as u32 % 90, 1, 1, 0],
            };
            // SAFETY: inside the mapped buffer.
            unsafe { words.add(i).write(groups) };
        }
        let items: Vec<(u64, u32, u64, &str)> =
            (0..DRAWS).map(|i| (guest.address + i as u64 * 16, 600, i as u64 * 16, "lanes")).collect();
        // SAFETY: test-owned objects, and every submission is waited for.
        unsafe {
            let pool = d
                .create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family), None)
                .unwrap();
            let queries = d
                .create_query_pool(
                    &vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2),
                    None,
                )
                .unwrap();
            let mut run = |lanes: bool| {
                rt.begin_batch();
                let info = vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1);
                let cmd = d.allocate_command_buffers(&info).unwrap()[0];
                d.begin_command_buffer(cmd, &Default::default()).unwrap();
                d.cmd_reset_query_pool(cmd, queries, 0, 2);
                d.cmd_write_timestamp2(cmd, S::ALL_COMMANDS, queries, 0);
                let offsets = rt.mesh_counts(d, cmd, &items, lanes).unwrap();
                d.cmd_write_timestamp2(cmd, S::ALL_COMMANDS, queries, 1);
                let all = [vk::MemoryBarrier2::default()
                    .src_stage_mask(S::ALL_COMMANDS)
                    .src_access_mask(A::MEMORY_WRITE)
                    .dst_stage_mask(S::ALL_COMMANDS)
                    .dst_access_mask(A::MEMORY_READ)];
                d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&all));
                let copies: Vec<_> = offsets
                    .iter()
                    .enumerate()
                    .map(|(i, &at)| vk::BufferCopy { src_offset: at, dst_offset: i as u64 * 16, size: 16 })
                    .collect();
                d.cmd_copy_buffer(cmd, rt.staging.handle, readback.handle, &copies);
                d.end_command_buffer(cmd).unwrap();
                let list = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
                d.queue_submit2(gpu.queue, &[vk::SubmitInfo2::default().command_buffer_infos(&list)], vk::Fence::null())
                    .unwrap();
                d.queue_wait_idle(gpu.queue).unwrap();
                let mut t = [0u64; 2];
                d.get_query_pool_results(queries, 0, &mut t, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)
                    .unwrap();
                let out = std::slice::from_raw_parts(readback.coherent_address().unwrap().as_ptr().cast::<[u32; 4]>(), DRAWS)
                    .to_vec();
                (out, (t[1] - t[0]) as f64 * f64::from(gpu.properties.limits.timestamp_period) / 1e6)
            };
            let (expected, _) = run(false);
            assert!(expected.iter().any(|g| g[0] == 600) && expected.iter().any(|g| g[0] == 0));
            for lanes in [false, true, false, true] {
                let (got, ms) = run(lanes);
                assert_eq!(got, expected);
                eprintln!("mesh counts | draws={DRAWS} lanes={lanes} ms={ms:.3} per draw us={:.3}", ms * 1e3 / DRAWS as f64);
            }
        }
    }

    #[test]
    fn gpu_indirect_draw_counts_have_a_cap() {
        use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
        let gpu = Gpu::open().expect("Vulkan GPU required");
        let rt = Runtime::new(&gpu).expect("create indirect guard runtime");
        let d = &gpu.device;
        const CAP: u32 = 4 << 20;
        let draws: [[u32; 4]; 6] = [
            [6, 100, 7, 0],
            [0xFFFF_FFFF, 1, 0, 0],
            [6, 1_000_000, 3, 0],
            [3000, 500, 0, 0],
            [0, 0xFFFF_FFFF, 0, 0],
            [4, 0x3F80_0000, 9, 0],
        ];
        let source = Buffer::new(&gpu, 256, Placement::Mapped).unwrap();
        let target = Buffer::new(&gpu, 256, Placement::Mapped).unwrap();
        let words = |buffer: &Buffer| buffer.coherent_address().unwrap().as_ptr().cast::<u32>();
        unsafe { std::ptr::copy_nonoverlapping(draws.as_ptr().cast::<u32>(), words(&source), 24) };
        let pipeline = create_pipeline(
            d,
            rt.layout,
            include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_indirect_guard_commands.spv")),
            c"guard_commands",
        )
        .unwrap();
        let mut push = [0; PUSH_BYTES as usize];
        push[..48].copy_from_slice(&push_48(
            [source.address, target.address, 0],
            [16, draws.len() as u32, u32::MAX, u32::MAX, 1, 0],
        ));
        push[48..56].copy_from_slice(&rt.log_buf.address.to_le_bytes());
        push[56..60].copy_from_slice(&42u32.to_le_bytes());
        push[60..].copy_from_slice(&CAP.to_le_bytes());
        unsafe {
            let pool = d
                .create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family), None)
                .unwrap();
            let cmd = d
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1),
                )
                .unwrap()[0];
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).unwrap();
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
            d.cmd_push_constants(cmd, rt.layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
            d.cmd_dispatch(cmd, 1, 1, 1);
            let read = [vk::MemoryBarrier2::default()
                .src_stage_mask(S::COMPUTE_SHADER)
                .src_access_mask(crate::gpu::SHADER_WRITES)
                .dst_stage_mask(S::HOST)
                .dst_access_mask(A::HOST_READ)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&read));
            d.end_command_buffer(cmd).unwrap();
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
            let list = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            d.queue_submit2(gpu.queue, &[vk::SubmitInfo2::default().command_buffer_infos(&list)], fence).unwrap();
            d.wait_for_fences(&[fence], true, 5_000_000_000).unwrap();
            d.destroy_fence(fence, None);
            d.destroy_command_pool(pool, None);
            d.destroy_pipeline(pipeline, None);
        }
        let out = unsafe { std::slice::from_raw_parts(words(&target), draws.len() * 8) };
        let counts: Vec<[u32; 3]> = out.chunks_exact(8).map(|c| [c[0], c[1], c[2]]).collect();
        assert_eq!(counts[0], [6, 100, 7], "an ordinary draw is left alone");
        assert_eq!(counts[1][0], 0, "garbage vertices");
        assert_eq!(counts[2][..2], [0, 0], "too much for one draw");
        assert_eq!(counts[3], [3000, 500, 0], "large but kept");
        assert_eq!(counts[4][0], 0);
        assert_eq!(counts[5][1], 0, "garbage instances");
        let log = unsafe { std::slice::from_raw_parts(words(&rt.log_buf), 4 + 4 * 8) };
        assert_eq!(log[0], 4, "one record for each count that stood out");
        let mut records: Vec<Vec<u32>> = log[4..].chunks_exact(8).map(|r| r[..6].to_vec()).collect();
        records.sort();
        assert_eq!(
            records,
            [
                vec![42, 4, 2, 4, 0x3F80_0000, 9],
                vec![42, 4, 2, 0xFFFF_FFFF, 1, 0],
                vec![42, 4, 4, 6, 1_000_000, 3],
                vec![42, 4, 6, 3000, 500, 0],
            ]
        );
    }
}

#[cfg(test)]
mod batch_indirect_guard_tests {
    use super::*;

    fn direct_op(cmd_index: usize, writes: &[(u64, u64)]) -> GuardPlanOp {
        GuardPlanOp::Dispatch {
            cmd_index,
            may_write: !writes.is_empty(),
            write_ranges: writes.to_vec(),
            indirect_arg: None,
            must_break: false,
        }
    }

    fn indirect_op(cmd_index: usize, arg: (u64, u64), writes: &[(u64, u64)]) -> GuardPlanOp {
        GuardPlanOp::Dispatch {
            cmd_index,
            may_write: !writes.is_empty(),
            write_ranges: writes.to_vec(),
            indirect_arg: Some(arg),
            must_break: false,
        }
    }

    #[test]
    fn compact_guard_defaults_and_reservation_boundaries() {
        use crate::live::{Id, default_value, def};
        for id in [Id::CompactGuards, Id::VramLedger] {
            assert_eq!(default_value(id), 0);
            assert!(!def(id).startup_only);
        }
        assert_eq!(STAGING_BYTES + JOBS_BYTES, 5 << 20);
        assert_eq!(replacement(0, 0, 0, STAGING_BYTES), None);
        assert_eq!(replacement(0, 0, 16, STAGING_BYTES), Some(16384));
        assert_eq!(replacement(16384, 16368, 16, STAGING_BYTES), None);
        assert_eq!(replacement(16384, 16368, 32, STAGING_BYTES), Some(32768));
        assert_eq!(replacement(JOBS_BYTES, JOBS_BYTES, 16, JOBS_BYTES), Some(JOBS_BYTES));
        assert_eq!(replacement(STAGING_BYTES, 0, STAGING_BYTES + 16, STAGING_BYTES), Some(STAGING_BYTES + 16));
    }

    #[test]
    fn compact_guard_never_splits_batch_outputs_or_truncates_uploads() {
        for count in [1, 512, 513, 2048, 2049, 32768, 32769, 262144, 262145] {
            let [outputs, jobs] = batch_space(count);
            assert_eq!(outputs, count as u64 * 16);
            assert!(jobs >= (count * 32).min(UPDATE_CHUNK_BYTES) as u64);
            assert!(jobs <= JOBS_BYTES);
            for (need, limit) in [(outputs, STAGING_BYTES), (jobs, JOBS_BYTES)] {
                for capacity in [16384, 65536, limit] {
                    for cursor in [0, 16, capacity - 16, capacity] {
                        match replacement(capacity, cursor, need, limit) {
                            Some(next) => {
                                assert!(cursor + need > capacity);
                                assert!(next >= need);
                                assert!(next <= limit.max(need));
                            }
                            None => assert!(cursor + need <= capacity),
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn compact_guard_growth_keeps_every_offset_in_its_generation() {
        let (mut size, mut cursor, mut generations) = (16384, 0, 1);
        for bytes in [16, 1024, 15344, 32, 65536, 16, STAGING_BYTES, 16] {
            if let Some(next) = replacement(size, cursor, bytes, STAGING_BYTES) {
                size = next;
                cursor = 0;
                generations += 1;
            }
            cursor += bytes;
            assert!(cursor <= size);
        }
        assert_eq!(generations, 5);
        assert_eq!(cursor, 16);
    }

    #[test]
    fn batch_indirect_guard_defaults_off_and_respects_env() {
        if std::env::var_os("OLDWOLF_BATCH_INDIRECT_GUARD").is_none() {
            assert!(!batch_indirect_guard());
        } else if std::env::var_os("OLDWOLF_BATCH_INDIRECT_GUARD").is_some_and(|v| v == "1") {
            assert!(batch_indirect_guard());
        }
    }

    #[test]
    fn fog_steps_are_known_programs_and_nobody_elses() {
        let table = crate::programs::table();
        for step in FOG_STEPS {
            assert!(fog_step(step) && fog_step(&format!("{step}0123456789abcdef")));
            let key = u64::from_str_radix(step, 16).unwrap();
            assert!(table.contains_key(&key), "{step} is no program of the title");
        }
        assert!(!fog_step("41686a940d532450") && !fog_step("6cf2") && !fog_step(""));
        assert_eq!(std::collections::HashSet::from(FOG_STEPS).len(), FOG_STEPS.len());
    }

    #[test]
    fn batch_indirect_guard_groups_independent_run_and_stops_at_title_barrier() {
        // 16 independent particle indirect dispatches writing disjoint particle buffers
        // [0x10000 + i*0x1000, +0x1000) while reading indirect args from [0x80000 + i*16, +12),
        // followed by a title PipelineSync barrier and a dependent indirect dispatch.
        let mut ops = Vec::new();
        for i in 0..16usize {
            let p = 0x10000 + (i as u64) * 0x1000;
            let a = 0x80000 + (i as u64) * 16;
            ops.push(indirect_op(i, (a, a + 12), &[(p, p + 0x1000)]));
        }
        ops.push(GuardPlanOp::BarrierOrOther);
        ops.push(indirect_op(17, (0x10000, 0x1000c), &[(0x90000, 0x91000)]));

        let plan = plan_indirect_guard_run(&ops, false, false);
        assert_eq!(plan.run_end, 16);
        assert_eq!(plan.batch_cmds, (0..16).collect::<Vec<_>>());
        assert!(!plan.intra_raw_break);
    }

    #[test]
    fn batch_indirect_guard_stops_and_inserts_barrier_on_intra_run_raw_overlap() {
        // Dispatch 0 writes [0x4000, 0x4100); Dispatch 1 reads indirect args from [0x4020, 0x402c)
        // with NO title barrier between them. Planner must refuse to hoist Dispatch 1's guard
        // before Dispatch 0 and signal `intra_raw_break = true`.
        let ops = vec![
            indirect_op(0, (0x2000, 0x200c), &[(0x4000, 0x4100)]),
            indirect_op(1, (0x4020, 0x402c), &[(0x5000, 0x5100)]),
            indirect_op(2, (0x6000, 0x600c), &[]),
        ];
        let p0 = plan_indirect_guard_run(&ops, false, false);
        assert_eq!(p0.run_end, 1);
        assert_eq!(p0.batch_cmds, vec![0]);
        assert!(p0.intra_raw_break, "overlapping write->indirect-arg must break with barrier");

        // Starting the next run at index 1 (after the intra-run compute barrier), 1 and 2 batch cleanly.
        let p1 = plan_indirect_guard_run(&ops[1..], false, false);
        assert_eq!(p1.run_end, 2);
        assert_eq!(p1.batch_cmds, vec![1, 2]);
        assert!(!p1.intra_raw_break);
    }

    #[test]
    fn batch_indirect_guard_respects_order_writes_feeds_cut_and_must_break() {
        let ops = vec![
            indirect_op(0, (0x2000, 0x200c), &[(0x3000, 0x3100)]),
            indirect_op(1, (0x4000, 0x400c), &[]),
        ];
        // Under order_writes (Core2TitleSync=0), writer at 0 must end the run so shader_writes runs before 1.
        let ow = plan_indirect_guard_run(&ops, true, false);
        assert_eq!(ow.run_end, 1);
        assert_eq!(ow.batch_cmds, vec![0]);
        assert!(!ow.intra_raw_break);

        // Under feeds_cut, writer at 0 must end the run so segment cut is respected.
        let fc = plan_indirect_guard_run(&ops, false, true);
        assert_eq!(fc.run_end, 1);
        assert_eq!(fc.batch_cmds, vec![0]);

        // must_break (e.g. split profiling / multi-command indirect) must never be hoisted across.
        let mb_ops = vec![
            indirect_op(0, (0x2000, 0x200c), &[]),
            GuardPlanOp::Dispatch {
                cmd_index: 1,
                may_write: false,
                write_ranges: Vec::new(),
                indirect_arg: None,
                must_break: true,
            },
            indirect_op(2, (0x4000, 0x400c), &[]),
        ];
        let mb0 = plan_indirect_guard_run(&mb_ops, false, false);
        assert_eq!(mb0.run_end, 1);
        assert_eq!(mb0.batch_cmds, vec![0]);
        let mb1 = plan_indirect_guard_run(&mb_ops[1..], false, false);
        assert_eq!(mb1.run_end, 1);
        assert!(mb1.batch_cmds.is_empty());
    }

    #[test]
    fn batch_indirect_guard_full_list_preserves_every_real_dependency() {
        // End-to-end schedule trace over a mixed command list:
        //   0: direct writer -> [0x1000, 0x1020)
        //   1: title barrier (PipelineSync)
        //   2..=5: 4 independent indirect dispatches (2 reads [0x1000, 0x100c) written by 0!)
        //   6: direct writer -> [0x7000, 0x7040) (same barrier-free run, disjoint from 2..=5)
        //   7: indirect reader of [0x7010, 0x701c) (overlaps 6 with NO title barrier!)
        //   8: indirect reader of [0x8000, 0x800c) (disjoint from 7)
        //   9: title barrier (PipelineSync)
        //  10: indirect reader of [0x9000, 0x900c)
        let list = vec![
            direct_op(0, &[(0x1000, 0x1020)]),
            GuardPlanOp::BarrierOrOther,
            indirect_op(2, (0x1000, 0x100c), &[(0x2000, 0x2100)]),
            indirect_op(3, (0x1010, 0x101c), &[(0x2100, 0x2200)]),
            indirect_op(4, (0x3000, 0x300c), &[(0x2200, 0x2300)]),
            indirect_op(5, (0x3010, 0x301c), &[(0x2300, 0x2400)]),
            direct_op(6, &[(0x7000, 0x7040)]),
            indirect_op(7, (0x7010, 0x701c), &[(0x9000, 0x9020)]),
            indirect_op(8, (0x8000, 0x800c), &[]),
            GuardPlanOp::BarrierOrOther,
            indirect_op(10, (0x9000, 0x900c), &[]),
        ];

        #[derive(Debug, PartialEq, Eq)]
        enum Event {
            TitleBarrier,
            IntraComputeBarrier,
            GuardBatch(Vec<usize>),
            GuardSingle(usize),
            RunDispatch(usize),
        }

        let mut trace = Vec::new();
        let mut i = 0usize;
        let mut preguard_until = 0usize;
        let mut intra_barrier_at = None;
        let mut batched_set = std::collections::HashSet::new();
        while i < list.len() {
            match &list[i] {
                GuardPlanOp::BarrierOrOther => {
                    trace.push(Event::TitleBarrier);
                    i += 1;
                }
                GuardPlanOp::Dispatch { cmd_index, indirect_arg, .. } => {
                    if intra_barrier_at == Some(i) {
                        intra_barrier_at = None;
                        trace.push(Event::IntraComputeBarrier);
                    }
                    if i >= preguard_until {
                        let plan = plan_indirect_guard_run(&list[i..], false, false);
                        preguard_until = i + plan.run_end.max(1);
                        if plan.intra_raw_break {
                            intra_barrier_at = Some(i + plan.run_end);
                        }
                        if plan.batch_cmds.len() >= 2 {
                            for &c in &plan.batch_cmds {
                                batched_set.insert(c);
                            }
                            trace.push(Event::GuardBatch(plan.batch_cmds));
                        }
                    }
                    if indirect_arg.is_some() && !batched_set.remove(cmd_index) {
                        trace.push(Event::GuardSingle(*cmd_index));
                    }
                    trace.push(Event::RunDispatch(*cmd_index));
                    i += 1;
                }
            }
        }

        // Verify expected batching: 2..=5 collapse into ONE GuardBatch; 7 & 8 collapse into ONE GuardBatch.
        assert!(trace.contains(&Event::GuardBatch(vec![2, 3, 4, 5])));
        assert!(trace.contains(&Event::GuardBatch(vec![7, 8])));
        assert!(trace.contains(&Event::GuardSingle(10)));

        // Helper: assert there is a barrier (TitleBarrier or IntraComputeBarrier) strictly between
        // `producer` execution and `consumer`'s guard!
        let pos_run = |c: usize| trace.iter().position(|e| *e == Event::RunDispatch(c)).unwrap();
        let pos_guard = |c: usize| {
            trace
                .iter()
                .position(|e| match e {
                    Event::GuardSingle(x) => *x == c,
                    Event::GuardBatch(xs) => xs.contains(&c),
                    _ => false,
                })
                .unwrap()
        };
        let has_barrier_between = |a: usize, b: usize| {
            assert!(a < b, "event {a} must precede {b}");
            trace[a + 1..b]
                .iter()
                .any(|e| matches!(e, Event::TitleBarrier | Event::IntraComputeBarrier))
        };

        // Real dependency 1: direct writer 0 -> TitleBarrier -> indirect consumers 2 & 3.
        assert!(has_barrier_between(pos_run(0), pos_guard(2)));
        assert!(has_barrier_between(pos_run(0), pos_guard(3)));
        // Real dependency 2: intra-run direct writer 6 -> IntraComputeBarrier -> indirect consumer 7.
        assert!(has_barrier_between(pos_run(6), pos_guard(7)));
        // Real dependency 3: indirect writer 7 -> TitleBarrier -> indirect consumer 10.
        assert!(has_barrier_between(pos_run(7), pos_guard(10)));
        // Every indirect dispatch's guard runs strictly before the dispatch itself.
        for c in [2, 3, 4, 5, 7, 8, 10] {
            assert!(pos_guard(c) < pos_run(c));
        }
    }
}
