//! Recorders: title commands to command buffers.
//!
//! A recorder translates and nothing else. It does not know what will be on
//! the queue in front of its command buffer, so it decides nothing that
//! depends on that: which textures it samples, what it writes and what it
//! stores for the title go into the [`Segment`], and the submit thread acts
//! on them in queue order. A recording that is thrown away leaves no trace.

use std::{
    collections::BTreeSet,
    ops::Range,
    sync::{Arc, atomic::Ordering},
    time::{Duration, Instant},
};

use anyhow::{Context, Result, bail};
use ash::vk::{self, AccessFlags2 as A, PipelineStageFlags2 as S};

use crate::{
    com::Ref,
    memory::Buffer,
    record::{Packet, Recording},
};

use super::{
    Execute, Shared, Slot,
    refresh::Refresh,
    slots::{self, Slots},
    waits,
    super::{
        BufferView, Command, DeferredCpuOp, Device, Resource, Written, binding_validate, bindless,
        checkpoints, descriptors, draw_markers, graphics, indirect, indirect_guard, mesh, net_diag, own_memory, pipeline,
        placed, reach::{Reach, Run}, title_memory, transfer, world_profile, writeback,
    },
};

use graphics::native::pass_stats;

/// One value the segment stores for the title, on the GPU, at its own place
/// among the segment's work.
#[derive(Clone, Copy, Debug)]
pub(super) struct TitleWrite {
    pub(super) address: u64,
    pub(super) bytes: u64,
    /// `None`: only the GPU knows it (a time, a copy of memory).
    pub(super) value: Option<u64>,
    pub(super) what: &'static str,
}

/// One recorded command buffer and everything the submit and retire threads
/// need to know about it.
pub(super) struct Segment {
    pub(super) ticket: u64,
    pub(super) slot: Slot,
    pub(super) frame: u64,
    pub(super) number: u64,
    pub(super) cut: &'static str,
    /// Textures it samples, for the look in queue order.
    pub(super) refresh: Vec<Refresh>,
    /// Meshes it draws, which have to be decoded in front of it.
    pub(super) decodes: Vec<mesh::DecodeJob>,
    pub(super) written: Vec<Ref<Resource>>,
    pub(super) has_native: bool,
    pub(super) native: Vec<pipeline::RecordedNative>,
    pub(super) dispatched: Vec<pipeline::RecordedDispatch>,
    pub(super) _drawn: Vec<graphics::DrawKeep>,
    pub(super) title_writes: Vec<TitleWrite>,
    /// Title memory its copies and in-place buffers write.
    pub(super) memory_writes: Vec<(u64, u64)>,
    pub(super) story: Vec<crate::guest::page_story::Written>,
    pub(super) lane: usize,
    /// It goes to the queue beside the main one.
    pub(super) aside: bool,
    /// What the GPU cannot do; nothing after the segment may run before it.
    pub(super) host_ops: Vec<DeferredCpuOp>,
    pub(super) copies: crate::copy_backing::Batch,
    pub(super) commands: usize,
    pub(super) draws: u32,
    pub(super) mesh_draws: u32,
    pub(super) dispatches: u32,
    pub(super) recorded_in: Duration,
    pub(super) trace: checkpoints::Trace,
    pub(super) world_profile: Option<world_profile::PendingBatch>,
    pub(super) markers: (u32, u32),
    pub(super) shaders: [Option<String>; 2],
    /// Cut at a store for `CORE2_STORES_MODE` alone, and right behind such a cut.
    pub(super) ends_at_store: bool,
    pub(super) behind_store: bool,
    /// Constants copied for it, to be compared (`RING_MIRROR`).
    pub(super) ring: Vec<super::super::ring::Copied>,
    pub(super) keep: Kept,
    #[cfg(test)]
    pub(super) first: usize,
}

/// Held until the GPU is done; only `writebacks` is looked at then.
#[derive(Default)]
pub(super) struct Kept {
    pub(super) _execute: Option<Arc<Execute>>,
    pub(super) _views: Vec<BufferView>,
    pub(super) _buffers: Vec<Arc<Buffer>>,
    pub(super) _copy_scratch: Vec<Buffer>,
    pub(super) _depth_scratch: Option<Arc<Buffer>>,
    pub(super) _detile_scratch: Option<Arc<Buffer>>,
    pub(super) writebacks: Vec<writeback::ImageWrite>,
}

// One allocation for the main queue, independent of recorder count and frames
// in flight. Each overwrite is ordered in submission order in copy_plane.
fn depth_scratch(shared: &Shared) -> Result<Option<Arc<Buffer>>> {
    let result = shared.depth_scratch.get_or_init(|| {
        let gpu = &shared.gpu;
        let bytes = transfer::DEPTH_SCRATCH_BYTES;
        let made = (|| -> Result<_> {
            if let Some((heap, _)) = gpu.primary_vram()
                && let Some(room) = gpu.heap_room(heap)
                && !crate::copy_backing::headroom_floor_allows(room, bytes, crate::copy_backing::vram_floor())
            {
                bail!("VRAM headroom floor");
            }
            let buffer = Buffer::block(gpu, bytes, u32::MAX)?;
            anyhow::ensure!(buffer.address != 0, "null device address");
            if let Some(resting) = &gpu.resting {
                resting.prefer(buffer.device_memory());
            }
            Ok(Arc::new(buffer))
        })();
        match &made {
            Ok(b) => eprintln!("oldwolf depth scratch | bytes={bytes} memory={:?} preferred={}", b.device_memory(), gpu.resting.is_some()),
            Err(e) => eprintln!("oldwolf depth scratch | fallback={e:#}"),
        }
        made
    });
    match result {
        Ok(buffer) => Ok(Some(buffer.clone())),
        Err(e) if crate::guest::is_device_lost(e) => Err(vk::Result::ERROR_DEVICE_LOST.into()),
        Err(_) => Ok(None),
    }
}

/// Descriptors brought up to date in one hold of the tables.
const SYNCED_AT_ONCE: usize = 64;

/// A recorder's own memory, so that steady recording allocates little.
#[derive(Default)]
pub(super) struct Scratch {
    statics: Slots,
    dynamics: Slots,
    writes: Slots,
    image_slots: Slots,
    copy_candidates: Vec<(u64, u32)>,
    depth_uavs: descriptors::FastSet<u64>,
    storage_images: descriptors::FastSet<u64>,
    storage_buffers: descriptors::FastSet<u64>,
    absent: Vec<Arc<descriptors::View>>,
    /// New textures without an image, see [`super::ahead`].
    met: Vec<Arc<descriptors::View>>,
    /// Those that get a tail, see [`super::super::tails`].
    tails: Vec<Arc<descriptors::View>>,
    export_views: Vec<Arc<descriptors::View>>,
    /// Descriptors the tables do not have as they are in title memory.
    stale: Vec<u64>,
    /// `dynamics` as they came, which is table by table.
    reachable: Vec<u64>,
    /// Tables already gone through, for reads and for writes: a hundred draws
    /// in a row name the same ones.
    tables: descriptors::FastSet<Run>,
    written: descriptors::FastSet<Run>,
    initialized: BTreeSet<vk::Image>,
    pass_indices: Vec<usize>,
    heap_bounds: Vec<(u64, u64)>,
    detile: Option<Arc<Buffer>>,
    /// Descriptors on their way into the native set.
    out: descriptors::Out,
}

impl Scratch {
    fn clear(&mut self) {
        let paged = crate::live::on(crate::live::Id::Core2SlotPages);
        self.statics.clear(paged);
        self.dynamics.clear(paged);
        self.writes.clear(paged);
        self.image_slots.clear(paged);
        self.copy_candidates.clear();
        self.depth_uavs.clear();
        self.storage_images.clear();
        self.storage_buffers.clear();
        self.absent.clear();
        self.met.clear();
        self.tails.clear();
        self.export_views.clear();
        self.stale.clear();
        self.reachable.clear();
        self.tables.clear();
        self.written.clear();
        self.initialized.clear();
        self.pass_indices.clear();
    }

    /// Notes what the command at `index` may write.
    fn note_writes(&mut self, writes: &Reach, index: usize) {
        for &at in writes.single() {
            self.writes.note(at, index);
        }
        for &run in writes.runs() {
            if self.written.insert(run) {
                run.slots().for_each(|at| {
                    self.writes.note(at, index);
                });
            }
        }
    }

    /// [`Self::note_writes`] by whole pages.
    fn note_writes_by_page(&mut self, writes: &Reach, index: usize) {
        for (name, mask) in slots::by_page(writes.single()) {
            self.writes.note_all(name, mask, index);
        }
        for &run in writes.runs() {
            if self.written.insert(run) {
                for (name, mask) in slots::run_by_page(run.start, run.count) {
                    self.writes.note_all(name, mask, index);
                }
            }
        }
    }

    /// [`Self::note_reachable`] by whole pages.
    fn note_reachable_by_page(&mut self, reach: &Reach, index: usize) {
        let mut note = |(name, mask): (u64, u128)| {
            let mask = mask & !self.statics.named(name);
            if mask != 0 {
                self.reachable.extend(slots::slots_in(name, self.dynamics.note_all(name, mask, index)));
            }
        };
        slots::by_page(reach.single()).for_each(&mut note);
        for &run in reach.runs() {
            if self.tables.insert(run) {
                slots::run_by_page(run.start, run.count).for_each(&mut note);
            }
        }
    }

    /// Notes what it may read by an index of its own. A table seen before
    /// has nothing new: its slots are in one of the two maps since then.
    fn note_reachable(&mut self, reach: &Reach, index: usize) {
        let mut note = |at: u64| {
            if !self.statics.has(at) && self.dynamics.note(at, index) {
                self.reachable.push(at);
            }
        };
        reach.single().iter().copied().for_each(&mut note);
        for &run in reach.runs() {
            if self.tables.insert(run) {
                run.slots().for_each(&mut note);
            }
        }
    }

    /// Notes what a descriptor of the segment names, once the tables have it.
    fn note_static(
        &mut self,
        at: u64,
        (kind, flags, global): descriptors::Meta,
        view: Option<&Arc<descriptors::View>>,
        writable: bool,
        track: bool,
        frame: u64,
        mut keep: impl FnMut(&Arc<descriptors::View>),
    ) {
        let written = flags & descriptors::OBS_FLAG_WRITABLE != 0;
        let writable = writable && written;
        match kind {
            descriptors::OBS_KIND_IMAGE => {
                let Some(view) = view else { return };
                keep(view);
                if let Some(texture) = &view.placed {
                    if crate::copy_backing::residency() {
                        texture.touch(frame);
                    }
                    if !view.is_resident() && texture.standalone_sampled() {
                        self.absent.push(view.clone());
                    }
                } else if crate::live::on(crate::live::Id::TargetsWakeUsed) {
                    wake_guest_image(view);
                }
                if flags & descriptors::OBS_FLAG_DEPTH_STORAGE != 0 {
                    self.depth_uavs.insert(at);
                }
                if writable {
                    self.storage_images.insert(at);
                }
                // Not a question of who orders the card's writes: with the
                // title's own waits alone (`CORE2_TITLE_SYNC`) `writable` is
                // off for every slot, and the water heights the title's CPU
                // reads never came back.
                if written && writeback::core2_export_candidate(view) {
                    self.export_views.push(view.clone());
                }
            }
            descriptors::OBS_KIND_BUFFER | descriptors::OBS_KIND_CONSTANT => {
                if writable && kind == descriptors::OBS_KIND_BUFFER {
                    self.storage_buffers.insert(at);
                }
                if track {
                    self.copy_candidates.push((at, global));
                }
            }
            _ => {}
        }
    }

    fn note_dynamic(&mut self, at: u64, meta: &descriptors::DynamicSlotMeta) {
        if meta.depth_uav {
            self.depth_uavs.insert(at);
        }
        if meta.storage_image {
            self.storage_images.insert(at);
        }
        if meta.storage_buffer {
            self.storage_buffers.insert(at);
        }
        if meta.copy_global != u32::MAX {
            self.copy_candidates.push((at, meta.copy_global));
        }
    }
}

/// Marks a non-placed render/storage target as actively used so `TARGETS_REST`
/// does not drop its memory priority to 0.0 when only `BINDING_USAGE`-free (V4)
/// shaders access it. Hot path: two relaxed atomic loads once per ~2 s report.
#[inline]
fn wake_guest_image(view: &descriptors::View) {
    if view.placed.is_none()
        && let super::super::Allocation::GuestImage { state, .. } = &view.resource.allocation
    {
        state.sampled();
    }
}

const FULL: [vk::MemoryBarrier2<'static>; 1] = [vk::MemoryBarrier2 {
    src_stage_mask: S::ALL_COMMANDS,
    src_access_mask: A::MEMORY_WRITE,
    dst_stage_mask: S::ALL_COMMANDS,
    dst_access_mask: A::from_raw(A::MEMORY_READ.as_raw() | A::MEMORY_WRITE.as_raw()),
    s_type: vk::StructureType::MEMORY_BARRIER_2,
    p_next: std::ptr::null(),
    _marker: std::marker::PhantomData,
}];

/// Everything written before, visible to everything after.
pub(super) unsafe fn full_barrier(d: &ash::Device, cmd: vk::CommandBuffer) {
    unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&FULL)) };
}

/// The segment opens with FULL. Until a draw, only compute (including
/// indirect argument reads) and transfers can have used memory since then.
/// Keep FULL's destination: even the next draw may consume these writes.
const COMPUTE_SRC: [vk::MemoryBarrier2<'static>; 1] = [vk::MemoryBarrier2 {
    src_stage_mask: S::from_raw(
        S::COMPUTE_SHADER.as_raw() | S::DRAW_INDIRECT.as_raw() | S::ALL_TRANSFER.as_raw(),
    ),
    src_access_mask: A::from_raw(A::SHADER_WRITE.as_raw() | A::TRANSFER_WRITE.as_raw()),
    ..FULL[0]
}];

pub(super) fn title_dependency(
    enabled: bool,
    graphics_active: bool,
    hidden_depth: bool,
) -> &'static [vk::MemoryBarrier2<'static>; 1] {
    if enabled && !graphics_active && !hidden_depth { &COMPUTE_SRC } else { &FULL }
}

pub(super) unsafe fn barrier(d: &ash::Device, cmd: vk::CommandBuffer, from: (S, A), to: (S, A)) {
    let scope = [vk::MemoryBarrier2::default()
        .src_stage_mask(from.0)
        .src_access_mask(from.1)
        .dst_stage_mask(to.0)
        .dst_access_mask(to.1)];
    unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&scope)) };
}

pub(super) const ANY: A = A::from_raw(A::MEMORY_READ.as_raw() | A::MEMORY_WRITE.as_raw());
pub(super) const MOVES: A = A::from_raw(A::TRANSFER_READ.as_raw() | A::TRANSFER_WRITE.as_raw());

/// Before a title-visible store: all work in front of it is finished and
/// what it wrote is in memory, as with the bottom-of-pipe event of the
/// console. The title gives memory to others once it reads the value: what
/// the GPU's cache still held then went over the new owner's.
pub(super) unsafe fn before_store(d: &ash::Device, cmd: vk::CommandBuffer) {
    unsafe { barrier(d, cmd, (S::ALL_COMMANDS, ANY), (S::ALL_TRANSFER | S::HOST, MOVES | A::HOST_READ)) };
}

/// After it: the title's CPU and all later work see the value and everything
/// written in front of it. With the value alone ([`STORES_NARROW`]) two
/// pictures took turns on the screen, and did not once the segment ended at
/// each store (run core2-16).
///
/// [`STORES_NARROW`]: super::trace::STORES_NARROW
pub(super) unsafe fn after_store(d: &ash::Device, cmd: vk::CommandBuffer) {
    if super::trace::stores() != super::trace::STORES_NARROW {
        unsafe { full_barrier(d, cmd) };
        super::waits::settled();
        return;
    }
    unsafe {
        barrier(
            d,
            cmd,
            (S::ALL_TRANSFER, A::TRANSFER_WRITE),
            (S::ALL_COMMANDS | S::HOST, A::MEMORY_READ | A::MEMORY_WRITE | A::HOST_READ),
        );
    }
}

/// Whether later work of the same command buffer may sample a texture made
/// from this memory: the refresh runs in front of a body, so the body ends.
fn feeds_texture(address: u64, bytes: u64) -> bool {
    placed::overlaps_texture(address, bytes) || crate::guest::core_textures::overlaps_watch(address, bytes)
}

/// Where the first store of `range` ends the segment, when it is known to.
/// Everything a segment is given has its descriptors looked up, so what comes
/// behind the store is left out from the start: a list with twenty stores in
/// it had its last commands looked up twenty times.
fn ends_at_store(execute: &Execute, range: &Range<usize>) -> Option<usize> {
    if !super::trace::stores_end() || !crate::live::on(crate::live::Id::Core2CutFirst) {
        return None;
    }
    let store = |&at: &usize| match *execute.command(at) {
        Command::Write { address, bytes, .. } => super::trace::store_ends(address, bytes as u64, false),
        Command::CopyMemory { dst, bytes, .. } => super::trace::store_ends(dst, bytes as u64, false),
        _ => false,
    };
    range.clone().find(store).map(|at| at + 1)
}

pub(super) struct Recorder<'a> {
    shared: &'a Arc<Shared>,
    owner: &'a Device,
    scratch: Scratch,
    recording: Recording<'a>,
    draw_pool: graphics::native::deferred::DrawPool,
    segment_holds: super::super::held::Holds,
    /// Of the commands being recorded.
    title_frame: u64,
    /// They come from a compute queue of the title.
    compute: bool,
}

/// What a queue without graphics can do, too.
fn fits_aside(command: &Command) -> bool {
    let color = |resource: &Ref<Resource>| resource.image().is_some_and(|image| image.aspect == vk::ImageAspectFlags::COLOR);
    match command {
        Command::NativeDispatch(_)
        | Command::PipelineSync(_)
        | Command::Write { .. }
        | Command::CopyMemory { .. }
        | Command::Own(_)
        | Command::Copy(_)
        | Command::WaitValue { .. } => true,
        Command::ImageCopy(copy) => color(&copy.src) && color(&copy.dst),
        Command::TextureTransfer(transfer) => color(&transfer.image),
        _ => false,
    }
}

impl<'a> Recorder<'a> {
    pub(super) fn new(shared: &'a Arc<Shared>) -> Self {
        Self {
            shared,
            owner: shared.owner(),
            scratch: Scratch::default(),
            recording: Recording::new(
                &shared.gpu.device,
                vk::CommandBuffer::null(),
                vk::PipelineLayout::null(),
                vk::Pipeline::null(),
                vk::QueryPool::null(),
            ),
            draw_pool: graphics::native::deferred::DrawPool::default(),
            segment_holds: super::super::held::Holds::with(true),
            title_frame: 0,
            compute: false,
        }
    }

    fn reset_draw_pool(&mut self) {
        if self.draw_pool.has_active() {
            self.draw_pool.clear_active();
        }
        let _ = self.segment_holds.take_buffers();
    }

    /// Records `range` of an execute, giving every finished segment to `out`
    /// in command order.
    pub(super) fn run(
        &mut self,
        lane: usize,
        compute: bool,
        execute: &Arc<Execute>,
        range: Range<usize>,
        cut: &'static str,
        mut out: impl FnMut(Box<Segment>),
    ) -> Result<()> {
        self.wait_pipelines(execute, range.clone())?;
        execute.far.call_once(|| super::far::bring_up(self.shared, execute.given));
        self.title_frame = execute.title_frame;
        self.compute = compute;
        // Ranges still to do, the next one last.
        let mut todo = vec![range];
        let mut behind_store = false;
        while let Some(range) = todo.pop() {
            if range.is_empty() {
                continue;
            }
            if self.shared.stopping() {
                return Ok(());
            }
            let (range, cut) = match ends_at_store(execute, &range) {
                Some(end) if end < range.end => {
                    todo.push(end..range.end);
                    (range.start..end, "store")
                }
                _ => (range, cut),
            };
            let len = range.len();
            let ticket = self.shared.open_ticket();
            let result = self.segment(lane, execute, range.clone(), ticket, cut);
            mesh::take_decodes();
            super::refresh::take_deferred(&mut Vec::new());
            let error = match result {
                Ok((mut segment, used)) => {
                    if let Some(segment) = &mut segment {
                        segment.behind_store = std::mem::replace(&mut behind_store, segment.ends_at_store);
                    }
                    #[cfg(test)]
                    let segment = match segment {
                        // As if a cut had been found after recording.
                        Some(segment) if super::tests::throw_away() => {
                            self.reset_draw_pool();
                            self.shared.close_ticket(ticket);
                            self.shared.give_slot(segment.slot);
                            todo.push(range);
                            continue;
                        }
                        segment => segment,
                    };
                    match segment {
                        #[cfg(test)]
                        Some(mut segment) => {
                            segment.first = range.start;
                            out(segment);
                        }
                        #[cfg(not(test))]
                        Some(segment) => out(segment),
                        None => self.shared.close_ticket(ticket),
                    }
                    if super::reuse::on() {
                        let commands: Vec<&Command> = (0..used)
                            .map(|i| self.draw_pool.command_or(i, execute.command(range.start + i)))
                            .collect();
                        super::reuse::recorded(self.owner, self.title_frame, &commands);
                    }
                    self.reset_draw_pool();
                    if used < len {
                        todo.push(range.start + used..range.end);
                    }
                    continue;
                }
                Err(error) => {
                    self.reset_draw_pool();
                    error
                }
            };
            self.shared.close_ticket(ticket);
            let pressure =
                crate::image_memory::scratch_budget() && crate::copy_backing::allocation_error(&error);
            let divisible = crate::copy_backing::is_submission_boundary(&error)
                || pressure
                || crate::guest::can_recover_import(&error);
            if divisible && len > 1 {
                let at = error
                    .downcast_ref::<crate::copy_backing::CopyAlias>()
                    .and_then(|alias| alias.split_at())
                    .filter(|&at| at > 0 && at < len)
                    .unwrap_or(len / 2);
                todo.push(range.start + at..range.end);
                todo.push(range.start..range.start + at);
            } else if pressure {
                if self.owner.removed.load(Ordering::Acquire) {
                    return Err(error);
                }
                self.shared.wait_any_retire(Duration::from_millis(32));
                crate::copy_backing::reclaim_idle_buffers();
                self.shared.gpu.trim_memory_blocks();
                crate::copy_backing::note_memory_wait(&error);
                todo.push(range);
            } else if crate::guest::can_recover_import(&error) {
                static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if N.fetch_add(1, Ordering::Relaxed) < 64 {
                    eprintln!("oldwolf command dropped | {}", checkpoints::command_label(0, execute.command(range.start)));
                }
                crate::guest::skip_failed_import(Err::<(), _>(error), "unsubmitted command")?;
            } else {
                return Err(error);
            }
        }
        Ok(())
    }

    /// Pipelines still being compiled are waited for before any slot or lock
    /// is held, and with this recorder's turn given to another.
    fn wait_pipelines(&self, execute: &Execute, range: Range<usize>) -> Result<()> {
        let stop = &self.shared.stop;
        for at in range {
            match execute.command(at) {
                Command::NativeDispatch(dispatch) => {
                    if dispatch.pipeline_pending() {
                        let since = Instant::now();
                        self.shared.blocking(|| dispatch.wait_pipeline_ready(stop));
                        self.shared.metrics.record_wait("pipeline_pending", since.elapsed());
                    }
                    if crate::pipeline_cache::demand_compute_pso() {
                        dispatch.prepare_pipeline()?;
                    }
                }
                Command::NativeDraw(draw) => {
                    if draw.pipeline_pending() {
                        let since = Instant::now();
                        self.shared.blocking(|| draw.wait_pipeline_ready(stop));
                        self.shared.metrics.record_wait("pipeline_pending", since.elapsed());
                    }
                    if self.shared.stopping() {
                        return Ok(());
                    }
                    draw.check_pipeline()?;
                }
                Command::DeferredDraw(draw_idx) => {
                    let (list, _) = execute.list_and_command(at);
                    let draw = list.deferred.draw(*draw_idx);
                    let device = list.deferred.device(self.owner);
                    if draw.pipeline_pending() {
                        let since = Instant::now();
                        self.shared.blocking(|| draw.wait_pipeline_ready(device, stop));
                        self.shared.metrics.record_wait("pipeline_pending", since.elapsed());
                    }
                    if self.shared.stopping() {
                        return Ok(());
                    }
                    draw.check_pipeline()?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Records a prefix of `range`; returns it and how many it holds.
    fn segment(
        &mut self,
        lane: usize,
        execute: &Arc<Execute>,
        range: Range<usize>,
        ticket: u64,
        cut: &'static str,
    ) -> Result<(Option<Box<Segment>>, usize)> {
        let _guard = bindless::RecordingGuard::new();
        let _defer = bindless::ScopedDeferRecordFlush::enter();
        let _deferred = super::refresh::Deferring::enter();
        let _waits = waits::Recording::enter();
        let started = Instant::now();
        let first_marker = draw_markers::next_seq();
        crate::fault::begin_submission();
        let number = crate::fault::submission_number();
        let frame = self.shared.frame.load(Ordering::Acquire);
        self.scratch.clear();
        let raw: Vec<(&super::super::RecordedList, &Command)> =
            range.clone().map(|at| execute.list_and_command(at)).collect();
        let has_deferred = raw.iter().any(|(_, c)| matches!(c, Command::DeferredDraw(_)));
        self.draw_pool.begin(if has_deferred { raw.len() } else { 0 });
        if raw.iter().any(|(_, c)| matches!(c, Command::Write { .. } | Command::CopyMemory { .. })) {
            self.owner
                .views
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .heap_bounds(&mut self.scratch.heap_bounds);
        }

        let plain = crate::live::on(crate::live::Id::Core2PlainImages);
        let mut images = descriptors::BatchImages::new(descriptors::reuse_ready_images() && !plain);
        let mut copies = crate::copy_backing::Batch::default();
        let mut skip = BTreeSet::new();
        let validate = binding_validate::validate_bindings() || binding_validate::guard_gpu_writes();
        let enforce = binding_validate::skip_invalid_bindings();
        let shared_records = if has_deferred && descriptors::side_by_side() && !validate && !enforce {
            self.root_leases_raw(&raw, &mut skip)?;
            self.settle_seeing_before_discover();
            self.discover_shared_fused(&raw, frame, &mut images, &mut copies, &mut skip, plain)?
        } else {
            if has_deferred {
                self.prepare_deferred_fallback(&raw, &mut skip)?;
            }
            let commands_tmp: Vec<&Command> = raw
                .iter()
                .enumerate()
                .map(|(i, &(_, c))| if has_deferred { self.draw_pool.command_or(i, c) } else { c })
                .collect();
            Self::root_leases(&commands_tmp, &mut skip)?;
            Self::discover(
                self.shared,
                self.owner,
                &mut self.scratch,
                self.title_frame,
                &commands_tmp,
                frame,
                &mut images,
                &mut copies,
                &mut skip,
            )
        };
        let segment_buffers = self.segment_holds.take_buffers();
        if raw.len() > 1 && !copies.is_empty() {
            copies.check_aliases(false).map_err(copy_error)?;
            copies.check_label_boundary()?;
        }
        self.materialize_absent(frame);
        let commands_vec: Vec<&Command> = raw
            .iter()
            .enumerate()
            .map(|(i, &(_, c))| if has_deferred { self.draw_pool.command_or(i, c) } else { c })
            .collect();
        let commands = commands_vec.as_slice();
        let _sources = copied_textures(commands);
        let mut feeds = Vec::new();
        if crate::live::on(crate::live::Id::Core2ShaderFeeds) {
            feeds.extend(copies.core_writes().filter(|&(address, bytes)| feeds_texture(address, bytes)));
            self.shared.stats.shader_feeds.fetch_add(feeds.len() as u64, Ordering::Relaxed);
        }

        // A shader's writes to a depth image go over a copy that needs graphics.
        let aside = self.compute
            && crate::live::int(crate::live::Id::SideQueue) != 0
            && self.shared.gpu.images_for_lanes
            && copies.is_empty()
            && self.scratch.depth_uavs.is_empty()
            && commands.iter().all(|command| fits_aside(command));
        let depth_buffer = if !aside && !self.scratch.depth_uavs.is_empty()
            && crate::live::on(crate::live::Id::DepthScratch)
        {
            depth_scratch(&self.shared)?
        } else {
            None
        };
        waits::aside(aside);
        let mut slot = self.shared.take_slot(aside)?;
        indirect_guard::use_local(&self.shared.gpu, slot.staging.take())?;
        let mut body = Body {
            stats: &self.shared.stats,
            lane,
            number,
            cut,
            frame,
            cached_images: (super::super::batch_image_cache_on() && !plain).then_some(&images),
            cached_records: shared_records.as_ref().filter(|_| !plain),
            slot: Handles { pool: slot.pool, cmd: slot.cmd, timestamps: slot.timestamps },
            trace: checkpoints::Trace::new_for(false),
            profile: None,
            mesh_indirect: None,
            feeds: !feeds.is_empty(),
            ends_at_store: false,
            written: Vec::new(),
            has_native: false,
            native: Vec::new(),
            dispatched: Vec::new(),
            drawn: Vec::new(),
            title_writes: Vec::new(),
            memory_writes: Vec::new(),
            story: Vec::new(),
            host_ops: Vec::new(),
            views: Vec::new(),
            buffers: segment_buffers,
            export_targets: Vec::new(),
            exported: false,
            writebacks: Vec::new(),
            times: 0,
            draws: 0,
            mesh_draws: 0,
            dispatches: 0,
        };
        self.recording.reset_for(slot.cmd, vk::PipelineLayout::null(), vk::Pipeline::null(), vk::QueryPool::null());
        mesh::defer_decodes(copies.in_place_writes());
        self.recording.copies = copies;
        self.recording.depth_scratch = depth_buffer;
        self.recording.detile_scratch.clone_from(&self.scratch.detile);
        let mut lap = super::reuse::on().then(Instant::now);
        // SAFETY: the slot is ours until the segment is dropped or retired.
        let result = unsafe {
            body.record(self.owner, &mut self.recording, &mut self.scratch, commands, &skip)
        };
        self.shared.stats.lap_if(super::Part::Body, &mut lap);
        slot.staging = indirect_guard::take_local();
        let mut copies = std::mem::take(&mut self.recording.copies);
        let copy_scratch = std::mem::take(&mut self.recording.copy_scratch);
        let detile_scratch = self.recording.detile_scratch.take();
        self.scratch.detile.clone_from(&detile_scratch);
        let result = result.and_then(|used| {
            if used > 1 && !copies.is_empty() {
                copies.check_aliases(false).map_err(copy_error)?;
                copies.check_label_boundary()?;
            }
            Ok(used)
        });
        if aside && result.is_ok() && (!copies.is_empty() || waits::goes_back()) {
            // The CPU's part of a copy needs commands on the main queue, and
            // so does the first clear of a depth image.
            drop(commands_vec);
            self.reset_draw_pool();
            drop(body);
            self.shared.give_slot(slot);
            mesh::take_decodes();
            super::refresh::take_deferred(&mut Vec::new());
            let compute = std::mem::replace(&mut self.compute, false);
            let again = self.segment(lane, execute, range, ticket, cut);
            self.compute = compute;
            return again;
        }
        let used = match result {
            Ok(used) => used,
            Err(error) => {
                drop(commands_vec);
                self.reset_draw_pool();
                drop(body);
                self.shared.give_slot(slot);
                return Err(error);
            }
        };
        let Body {
            trace, profile, written, has_native, native, dispatched, drawn, title_writes, mut memory_writes, story,
            host_ops, views, buffers, writebacks, draws, mesh_draws, dispatches, ends_at_store, ..
        } = body;
        if super::uses::wanted(profile.as_ref()) {
            let rows = super::uses::rows(self.owner, number, lane, self.compute, &commands[..used]);
            world_profile::note_uses(rows);
        }
        memory_writes.extend(copies.in_place_writes());
        memory_writes.extend(feeds);
        let writes = memory_writes
            .iter()
            .copied()
            .chain(title_writes.iter().map(|write| (write.address, write.bytes)))
            .chain(copies.all_in_place_writes());
        crate::guest::core_memory::hot::used(
            copies.core_ranges().chain(writes.map(|(start, bytes)| (start, bytes, true))),
        );
        let mut refresh = Vec::new();
        super::refresh::take_deferred(&mut refresh);
        let decodes = mesh::take_decodes();
        let shader = |at: Option<usize>| at.map(|at| checkpoints::command_label(at, commands[at]));
        let shaders = |c: &&Command| matches!(c, Command::NativeDraw(_) | Command::NativeDispatch(_));
        let cut = if used < commands.len() { "feeds_later_work" } else { cut };
        cuts::note(cut, draws + dispatches);
        let segment = Box::new(Segment {
            ticket,
            slot,
            frame,
            number,
            cut,
            refresh,
            decodes,
            written,
            has_native,
            native,
            dispatched,
            _drawn: drawn,
            title_writes,
            memory_writes,
            story,
            lane,
            aside,
            host_ops,
            copies,
            commands: used,
            draws,
            mesh_draws,
            dispatches,
            recorded_in: started.elapsed(),
            trace,
            world_profile: profile.map(|profile| profile.finish()),
            markers: (first_marker, draw_markers::next_seq()),
            shaders: [
                shader(commands[..used].iter().position(shaders)),
                shader(commands[..used].iter().rposition(shaders)),
            ],
            ends_at_store,
            behind_store: false,
            ring: self.scratch.out.ring.take_copied(),
            keep: Kept {
                _execute: Some(execute.clone()),
                _views: views,
                _buffers: buffers,
                _copy_scratch: copy_scratch,
                _depth_scratch: self.recording.depth_scratch.take(),
                _detile_scratch: detile_scratch,
                writebacks,
            },
            #[cfg(test)]
            first: 0,
        });
        self.shared.stats.recorded(segment.recorded_in);
        #[cfg(test)]
        super::tests::disturb();
        Ok((Some(segment), used))
    }

    /// Commands whose writable root buffers the title has unmapped since are
    /// left out.
    fn root_leases(commands: &[&Command], skip: &mut BTreeSet<usize>) -> Result<()> {
        if !title_memory::root_ranges() {
            return Ok(());
        }
        for (index, command) in commands.iter().enumerate() {
            let (counter, cause) = match command {
                Command::NativeDraw(draw) if !draw.writable_roots_live() => {
                    (&crate::status::SKIPPED_DRAWS, "graphics_root_unavailable")
                }
                Command::NativeDispatch(dispatch) if !dispatch.writable_roots_live() => {
                    if crate::guest::root_host::direct_xmem() && dispatch.uses_in_place() {
                        bail!("direct-root dispatch lost its title mapping before execution");
                    }
                    (&crate::status::SKIPPED_DISPATCHES, "compute_root_unavailable")
                }
                _ => continue,
            };
            crate::status::skip(counter, cause);
            skip.insert(index);
        }
        Ok(())
    }

    fn root_leases_raw(
        &self,
        raw: &[(&super::super::RecordedList, &Command)],
        skip: &mut BTreeSet<usize>,
    ) -> Result<()> {
        if !title_memory::root_ranges() {
            return Ok(());
        }
        for (index, (_, command)) in raw.iter().enumerate() {
            let (counter, cause) = match command {
                Command::NativeDraw(draw) if !draw.writable_roots_live() => {
                    (&crate::status::SKIPPED_DRAWS, "graphics_root_unavailable")
                }
                Command::NativeDispatch(dispatch) if !dispatch.writable_roots_live() => {
                    if crate::guest::root_host::direct_xmem() && dispatch.uses_in_place() {
                        bail!("direct-root dispatch lost its title mapping before execution");
                    }
                    (&crate::status::SKIPPED_DISPATCHES, "compute_root_unavailable")
                }
                _ => continue,
            };
            crate::status::skip(counter, cause);
            skip.insert(index);
        }
        Ok(())
    }

    fn settle_seeing_before_discover(&mut self) {
        let owner = self.owner;
        let scratch = &mut self.scratch;
        let started = Instant::now();
        let ahead = super::ahead::limit() != 0;
        let fresh = crate::live::on(crate::live::Id::TextureFresh);
        let unused = crate::live::int(crate::live::Id::CopyUnused) != 0;
        let tails = super::super::tails::on();
        let now = self.shared.frame.load(Ordering::Acquire);
        let first = super::super::tails::first(now);
        let (met, small) = (&mut scratch.met, &mut scratch.tails);
        let mut given = 0;
        let settled = descriptors::settle_seeing(owner, &mut |view, early| {
            if tails && view.ask_tail() {
                if early && given < super::super::tails::AT_ONCE {
                    given += 1;
                    self.shared.tails.attend(view);
                } else {
                    small.push(view.clone());
                }
            }
            if ahead && super::ahead::wants(view) {
                met.push(view.clone());
            } else if fresh && view.has_old_bytes() {
                let small = (first || unused) && self.shared.tails.instead(view, now);
                let same = || view.placed.as_ref().is_some_and(|texture| {
                    super::super::tails::another(texture, now) && texture.looks_the_same()
                });
                if !small && !(unused && same()) {
                    self.shared.renew.push(view);
                }
            }
        });
        if given != 0 {
            self.shared.ahead.look_after();
        }
        self.shared.ahead.give_tails(small);
        self.shared.ahead.meet(met);
        self.shared.stats.settled.fetch_add(settled as u64, Ordering::Relaxed);
        self.shared.stats.part(super::Part::Settle, started.elapsed());
    }

    fn prepare_deferred_fallback(
        &mut self,
        raw: &[(&super::super::RecordedList, &Command)],
        skip: &mut BTreeSet<usize>,
    ) -> Result<()> {
        let _mappings = crate::guest::root_host::enabled().then(super::super::held::title_memory_reading);
        let views = descriptors::Look::new(self.owner);
        let (set, layout) = views.native().context("native set unavailable")?;
        let hoisted_epochs = Some(bindless::RootCacheEpochs::current());
        let mut sink = graphics::native::deferred::KeepAllStatics;
        for (index, &(list, command)) in raw.iter().enumerate() {
            let Command::DeferredDraw(draw_idx) = command else { continue };
            let list_key = std::ptr::from_ref(list).addr();
            if self
                .draw_pool
                .prepare_one(
                    self.owner,
                    list_key,
                    &list.deferred,
                    *draw_idx,
                    index,
                    set,
                    layout,
                    &views,
                    hoisted_epochs,
                    &self.segment_holds,
                    &mut sink,
                )?
                .is_none()
            {
                skip.insert(index);
            }
        }
        Ok(())
    }

    /// Single-pass fused `DeferredDraw` preparation + shared descriptor discovery.
    fn discover_shared_fused(
        &mut self,
        raw: &[(&super::super::RecordedList, &Command)],
        frame: u64,
        images: &mut descriptors::BatchImages,
        copies: &mut crate::copy_backing::Batch,
        skip: &mut BTreeSet<usize>,
        plain: bool,
    ) -> Result<Option<bindless::Shared>> {
        struct SharedSink<'a, 'b, F> {
            cursor: &'a mut descriptors::Cursor<'b>,
            scratch: &'a mut Scratch,
            images: &'a mut descriptors::BatchImages,
            index: usize,
            order_writes: bool,
            tracked: &'a F,
            cache: bool,
            frame: u64,
            keep_all_reads: bool,
        }

        impl<F: Fn(u8) -> bool> graphics::native::deferred::StaticSink for SharedSink<'_, '_, F> {
            #[inline]
            fn spans(&mut self) -> Option<&mut super::super::spans::Spans> {
                Some(self.cursor.spans())
            }

            #[inline]
            fn on_static_read(&mut self, at: u64) -> bool {
                if self.scratch.statics.note(at, self.index) {
                    if !self.scratch.dynamics.is_empty()
                        && let Some(first) = self.scratch.dynamics.remove(at)
                    {
                        self.scratch.statics.set(at, first);
                    }
                    if let Some((meta, view)) = self.cursor.sync(at, false) {
                        let is_image = meta.0 == descriptors::OBS_KIND_IMAGE;
                        if is_image {
                            self.scratch.image_slots.note(at, self.index);
                        }
                        let cache = self.cache;
                        let images = &mut self.images;
                        self.scratch.note_static(
                            at,
                            meta,
                            view,
                            self.order_writes,
                            (self.tracked)(meta.1),
                            self.frame,
                            |view| {
                                if cache {
                                    images.views.insert(at, view.clone());
                                }
                            },
                        );
                        return is_image || self.keep_all_reads;
                    }
                    return self.keep_all_reads;
                }
                self.keep_all_reads
                    || (!self.scratch.image_slots.is_empty() && self.scratch.image_slots.has(at))
            }
        }

        let owner = self.owner;
        let scratch = &mut self.scratch;
        let order_writes = waits::order_writes();
        let track = crate::copy_backing::enabled();
        let cache = super::super::batch_image_cache_on();
        let fast = crate::live::on(crate::live::Id::Core2FastSlots);
        let writes_only = fast && !crate::guest::core_memory::hot::wants_reads();
        let tracked = |flags: u8| track && !(writes_only && flags & descriptors::OBS_FLAG_PLAIN != 0);
        copies.note_core_writes_only(writes_only);
        let keep_all_reads = !track
            || plain
            || !cache
            || crate::live::on(crate::live::Id::SyncElideDisjoint)
            || crate::live::on(crate::live::Id::FrameUses)
            || super::reuse::on()
            || super::super::table_image_trace::enabled();

        let mut lap = super::reuse::on().then(Instant::now);
        let mut out = std::mem::take(&mut scratch.out);
        out.begin(fast);
        out.ring.begin(&self.shared.gpu, frame);
        out.seen = super::reuse::Seen::new(self.title_frame);
        let mut changed = 0;
        let by_page = scratch.statics.paged() && crate::live::on(crate::live::Id::Core2SlotMasks);
        let ahead = crate::live::int(crate::live::Id::Core2SlotsAhead).max(0) as usize;
        let mut last: Option<(&[u64], [&Reach; 2])> = None;
        let chunk = Some(super::super::discovery_chunk()).filter(|&chunk| chunk != 0).unwrap_or(usize::MAX);
        let native_handles = descriptors::Look::Title(&owner.authored).native();

        for (part, some) in raw.chunks(chunk).enumerate() {
            let _mappings = crate::guest::root_host::enabled().then(super::super::held::title_memory_reading);
            let hoisted_epochs = Some(bindless::RootCacheEpochs::current());
            let tables = descriptors::shared(&owner.views);
            let (set, layout) = match native_handles.or_else(|| tables.bindless.as_ref().map(|b| (b.set, b.layout))) {
                Some(pair) => pair,
                None => {
                    out.end();
                    scratch.out = out;
                    anyhow::bail!("native set unavailable");
                }
            };
            let mut cursor = descriptors::Cursor::new(&tables, owner, &mut out);
            for (offset, &(list, command)) in some.iter().enumerate() {
                let index = part * chunk + offset;
                if skip.contains(&index) {
                    continue;
                }
                copies.set_command(Some(index));
                if let Command::DeferredDraw(draw_idx) = command {
                    last = None;
                    let list_key = std::ptr::from_ref(list).addr();
                    let prepared = {
                        let mut sink = SharedSink {
                            cursor: &mut cursor,
                            scratch,
                            images,
                            index,
                            order_writes,
                            tracked: &tracked,
                            cache,
                            frame,
                            keep_all_reads,
                        };
                        self.draw_pool.prepare_one(
                            owner,
                            list_key,
                            &list.deferred,
                            *draw_idx,
                            index,
                            set,
                            layout,
                            &*tables,
                            hoisted_epochs,
                            &self.segment_holds,
                            &mut sink,
                        )
                    };
                    match prepared {
                        Ok(Some((pool_slot, reused))) => {
                            let d = self.draw_pool.native_draw(pool_slot);
                            d.track_copy_roots(copies);
                            if !reused {
                                let writes = d.copy_write_handles();
                                let dynamics = d.dynamic_sync_handles();
                                if by_page {
                                    if !writes.is_empty() {
                                        scratch.note_writes_by_page(writes, index);
                                    }
                                    if !dynamics.is_empty() {
                                        scratch.note_reachable_by_page(dynamics, index);
                                    }
                                } else {
                                    if !writes.is_empty() {
                                        scratch.note_writes(writes, index);
                                    }
                                    if !dynamics.is_empty() {
                                        scratch.note_reachable(dynamics, index);
                                    }
                                }
                            }
                        }
                        Ok(None) => {
                            skip.insert(index);
                        }
                        Err(err) => {
                            drop(cursor);
                            drop(tables);
                            out.end();
                            scratch.out = out;
                            return Err(err);
                        }
                    }
                    continue;
                }
                let lists = match command {
                    Command::NativeDispatch(d) => {
                        d.track_copy_roots(copies);
                        (d.static_sync_handles(), [d.dynamic_sync_handles(), d.copy_write_handles()])
                    }
                    Command::NativeDraw(d) => {
                        d.track_copy_roots(copies);
                        (d.static_sync_handles(), [d.dynamic_sync_handles(), d.copy_write_handles()])
                    }
                    _ => continue,
                };
                if last == Some(lists) {
                    continue;
                }
                last = Some(lists);
                let (statics, [dynamics, writes]) = lists;
                if by_page {
                    scratch.note_writes_by_page(writes, index);
                    for (name, mask) in slots::by_page(statics) {
                        let new = scratch.statics.note_all(name, mask, index);
                        if new == 0 {
                            continue;
                        }
                        let earlier = if scratch.dynamics.is_empty() { 0 } else { scratch.dynamics.named(name) & new };
                        for at in slots::slots_in(name, earlier) {
                            if let Some(first) = scratch.dynamics.remove(at) {
                                scratch.statics.set(at, first);
                            }
                        }
                        let mut coming = slots::slots_in(name, if ahead == 0 { 0 } else { new });
                        coming.by_ref().take(ahead).for_each(|at| cursor.ahead(at));
                        for at in slots::slots_in(name, new) {
                            if let Some(at) = coming.next() {
                                cursor.ahead(at);
                            }
                            let Some((meta, view)) = cursor.sync(at, false) else { continue };
                            if meta.0 == descriptors::OBS_KIND_IMAGE {
                                scratch.image_slots.note(at, index);
                            }
                            scratch.note_static(at, meta, view, order_writes, tracked(meta.1), frame, |view| {
                                if cache {
                                    images.views.insert(at, view.clone());
                                }
                            });
                        }
                    }
                    scratch.note_reachable_by_page(dynamics, index);
                    continue;
                }
                scratch.note_writes(writes, index);
                let coming = |at: Option<&u64>, statics: &slots::Slots, cursor: &descriptors::Cursor<'_>| {
                    if let Some(&at) = at.filter(|&&at| !statics.has(at)) {
                        cursor.ahead(at);
                    }
                };
                for at in &statics[..ahead.min(statics.len())] {
                    coming(Some(at), &scratch.statics, &cursor);
                }
                for (place, &at) in statics.iter().enumerate() {
                    if ahead != 0 {
                        coming(statics.get(place + ahead), &scratch.statics, &cursor);
                    }
                    if !scratch.statics.note(at, index) {
                        continue;
                    }
                    if !scratch.dynamics.is_empty()
                        && let Some(first) = scratch.dynamics.remove(at)
                    {
                        scratch.statics.set(at, first);
                    }
                    let Some((meta, view)) = cursor.sync(at, false) else { continue };
                    if meta.0 == descriptors::OBS_KIND_IMAGE {
                        scratch.image_slots.note(at, index);
                    }
                    scratch.note_static(at, meta, view, order_writes, tracked(meta.1), frame, |view| {
                        if cache {
                            images.views.insert(at, view.clone());
                        }
                    });
                }
                scratch.note_reachable(dynamics, index);
            }
            changed += cursor.changed;
        }
        self.shared.stats.lap_if(super::Part::Known, &mut lap);
        let export_on = writeback::core2_export_enabled();
        let wake_targets = crate::live::on(crate::live::Id::TargetsWakeUsed);
        let reachable = std::mem::take(&mut scratch.reachable);
        for slots in reachable.chunks(4096) {
            let tables = descriptors::shared(&owner.views);
            let mut cursor = descriptors::Cursor::new(&tables, owner, &mut out);
            for (place, &at) in slots.iter().enumerate() {
                if ahead != 0
                    && let Some(&at) = slots.get(place + ahead)
                {
                    cursor.ahead(at);
                }
                if scratch.dynamics.has(at) {
                    let synced = cursor.sync(at, true);
                    if let Some(((descriptors::OBS_KIND_IMAGE, flags, _), Some(view))) = synced {
                        if wake_targets {
                            wake_guest_image(view);
                        }
                        if export_on
                            && flags & descriptors::OBS_FLAG_WRITABLE != 0
                            && writeback::core2_export_candidate(view)
                        {
                            scratch.export_views.push(view.clone());
                        }
                    }
                    let meta = synced.map(|(meta, _)| meta);
                    let track = tracked(meta.map_or(0, |(_, flags, _)| flags));
                    scratch.note_dynamic(at, &descriptors::Tables::dynamic_meta(meta, order_writes, track));
                }
            }
            changed += cursor.changed;
        }
        scratch.reachable = reachable;
        out.end();
        self.shared.stats.lap_if(super::Part::Indexed, &mut lap);
        if let Some(seen) = out.seen.take() {
            seen.count();
        }
        scratch.out = out;
        self.shared.stats.synced.fetch_add(changed as u64, Ordering::Relaxed);
        let tables = descriptors::shared(&owner.views);
        if track {
            for &(at, global) in &scratch.copy_candidates {
                let first = scratch.statics.get(at).or_else(|| scratch.dynamics.get(at));
                let write = scratch.writes.get(at);
                copies.set_commands(first, write);
                if global != u32::MAX {
                    tables.track_copy_global(global, write.is_some(), copies);
                } else {
                    tables.track_copy_slot(at, write.is_some(), copies);
                }
            }
            copies.note_discovery(raw.len(), scratch.statics.len(), scratch.dynamics.len());
        }
        copies.clear_command();
        self.shared.stats.lap_if(super::Part::Track, &mut lap);
        Ok(cache.then(|| tables.bindless.as_ref().map(|b| b.shared.clone())).flatten())
    }

    /// Brings every descriptor the commands can reach up to date and notes
    /// what kind of memory each names, under the shared table lock.
    #[allow(clippy::too_many_arguments)]
    fn discover(
        shared: &Arc<Shared>,
        owner: &Device,
        scratch: &mut Scratch,
        title_frame: u64,
        commands: &[&Command],
        frame: u64,
        images: &mut descriptors::BatchImages,
        copies: &mut crate::copy_backing::Batch,
        skip: &mut BTreeSet<usize>,
    ) -> Option<bindless::Shared> {
        let validate = binding_validate::validate_bindings() || binding_validate::guard_gpu_writes();
        let enforce = binding_validate::skip_invalid_bindings();
        if !validate
            && !enforce
            && !commands.iter().any(|c| matches!(c, Command::NativeDraw(_) | Command::NativeDispatch(_)))
        {
            return None;
        }
        let order_writes = waits::order_writes();
        let track = crate::copy_backing::enabled();
        let cache = super::super::batch_image_cache_on();
        let started = Instant::now();
        // The title has just written these, so no shader has sampled them.
        let ahead = super::ahead::limit() != 0;
        let fresh = crate::live::on(crate::live::Id::TextureFresh);
        let unused = crate::live::int(crate::live::Id::CopyUnused) != 0;
        let tails = super::super::tails::on();
        let now = shared.frame.load(Ordering::Acquire);
        let first = super::super::tails::first(now);
        let (met, small) = (&mut scratch.met, &mut scratch.tails);
        let mut given = 0;
        let settled = descriptors::settle_seeing(owner, &mut |view, early| {
            if tails && view.ask_tail() {
                // Now, and no recorder goes on before it is there: the title
                // may use it in what we are about to record. Not when it loads
                // thousands at once.
                if early && given < super::super::tails::AT_ONCE {
                    given += 1;
                    shared.tails.attend(view);
                } else {
                    small.push(view.clone());
                }
            }
            if ahead && super::ahead::wants(view) {
                met.push(view.clone());
            } else if fresh && view.has_old_bytes() {
                // Here and not later: who waits for this part of the
                // descriptors may use it in a segment before ours.
                let small = (first || unused) && shared.tails.instead(view, now);
                // Old for its watch, and the first shader that samples it gets it copied.
                let same = || view.placed.as_ref().is_some_and(|texture| {
                    super::super::tails::another(texture, now) && texture.looks_the_same()
                });
                if !small && !(unused && same()) {
                    shared.renew.push(view);
                }
            }
        });
        if given != 0 {
            shared.ahead.look_after();
        }
        shared.ahead.give_tails(small);
        shared.ahead.meet(met);
        shared.stats.settled.fetch_add(settled as u64, Ordering::Relaxed);
        shared.stats.part(super::Part::Settle, started.elapsed());
        if descriptors::side_by_side() && !validate && !enforce {
            return Self::discover_shared(shared, owner, scratch, title_frame, commands, frame, images, copies, skip);
        }
        let mut pass = binding_validate::ValidationPass::default();
        let mut views = descriptors::ViewsAccess::new(&owner.views, super::super::discovery_read());
        let records = if cache { views.bindless.as_ref().map(|b| b.shared.clone()) } else { None };
        let mut last: Option<(&[u64], [&Reach; 2])> = None;
        for (index, &command) in commands.iter().enumerate() {
            if skip.contains(&index) {
                continue;
            }
            copies.set_command(Some(index));
            let mut valid = true;
            let lists = match command {
                Command::NativeDispatch(d) => {
                    if validate {
                        valid &= d.validate_bindings(&views, &mut pass);
                    }
                    d.track_copy_roots(copies);
                    (d.static_sync_handles(), [d.dynamic_sync_handles(), d.copy_write_handles()])
                }
                Command::NativeDraw(d) => {
                    if validate {
                        valid &= d.validate_bindings(&views, &mut pass);
                        for (slot, target) in d.targets().enumerate() {
                            valid &= binding_validate::check_attachment(target, d.shader_name(), slot);
                        }
                    }
                    d.track_copy_roots(copies);
                    (d.static_sync_handles(), [d.dynamic_sync_handles(), d.copy_write_handles()])
                }
                _ => continue,
            };
            if enforce && !valid {
                skip.insert(index);
                continue;
            }
            if last != Some(lists) {
                last = Some(lists);
                let (statics, [dynamics, writes]) = lists;
                scratch.note_writes(writes, index);
                for &at in statics {
                    if !scratch.statics.note(at, index) {
                        continue;
                    }
                    if let Some(first) = scratch.dynamics.remove(at) {
                        scratch.statics.set(at, first);
                    }
                    match views.known_static(at) {
                        Some(meta) => {
                            let view = views.image_slot_unchecked(at);
                            scratch.note_static(at, meta, view.as_ref(), order_writes, track, frame, |view| {
                                if cache {
                                    images.views.insert(at, view.clone());
                                }
                            });
                        }
                        None => scratch.stale.push(at),
                    }
                }
                scratch.note_reachable(dynamics, index);
            }
            let chunk = super::super::discovery_chunk();
            if chunk != 0 && index % chunk == chunk - 1 {
                views.flush_pending();
                drop(views);
                views = descriptors::ViewsAccess::new(&owner.views, super::super::discovery_read());
            }
        }
        // The title fills most of its tables by copying records itself, so a
        // segment names thousands of slots nobody has told us about. They are
        // brought up to date many at a time: one by one, each took the tables
        // for itself, and the recorders waited for each other half of their
        // time (run core2-05).
        let mut stale = std::mem::take(&mut scratch.stale);
        let found = stale.len();
        for slots in stale.chunks(SYNCED_AT_ONCE) {
            let metas = views.sync_statics(owner, slots);
            for (&at, meta) in slots.iter().zip(metas) {
                let Some(meta) = meta else { continue };
                let view = views.image_slot_unchecked(at);
                scratch.note_static(at, meta, view.as_ref(), order_writes, track, frame, |view| {
                    if cache {
                        images.views.insert(at, view.clone());
                    }
                });
            }
        }
        stale.clear();
        let export_on = writeback::core2_export_enabled();
        let wake_targets = crate::live::on(crate::live::Id::TargetsWakeUsed);
        let dynamics: Vec<u64> = scratch.reachable.iter().copied().filter(|&at| scratch.dynamics.has(at)).collect();
        for at in dynamics {
            match views.known_dynamic(at, order_writes, track) {
                Some(meta) => {
                    if export_on || wake_targets {
                        if let Some(view) = views.image_slot_unchecked(at) {
                            if wake_targets {
                                wake_guest_image(&view);
                            }
                            if export_on && writeback::core2_export_candidate(&view) {
                                scratch.export_views.push(view);
                            }
                        }
                    }
                    scratch.note_dynamic(at, &meta);
                }
                None => stale.push(at),
            }
        }
        for slots in stale.chunks(SYNCED_AT_ONCE) {
            let metas = views.sync_dynamics(owner, slots, order_writes, track);
            for (&at, meta) in slots.iter().zip(&metas) {
                if export_on || wake_targets {
                    if let Some(view) = views.image_slot_unchecked(at) {
                        if wake_targets {
                            wake_guest_image(&view);
                        }
                        if export_on && writeback::core2_export_candidate(&view) {
                            scratch.export_views.push(view);
                        }
                    }
                }
                scratch.note_dynamic(at, meta);
            }
        }
        shared.stats.synced.fetch_add((found + stale.len()) as u64, Ordering::Relaxed);
        stale.clear();
        scratch.stale = stale;
        if track {
            for &(at, global) in &scratch.copy_candidates {
                let first = scratch.statics.get(at).or_else(|| scratch.dynamics.get(at));
                let write = scratch.writes.get(at);
                copies.set_commands(first, write);
                if global != u32::MAX {
                    views.track_copy_global(global, write.is_some(), copies);
                } else {
                    views.track_copy_slot(at, write.is_some(), copies);
                }
            }
            copies.note_discovery(commands.len(), scratch.statics.len(), scratch.dynamics.len());
        }
        copies.clear_command();
        views.flush_pending();
        drop(views);
        if validate || enforce {
            for (index, command) in commands.iter().enumerate() {
                if !command.validate_other_bindings(owner) && enforce {
                    skip.insert(index);
                }
            }
        }
        records
    }

    /// The same next to other recorders, which wait for us only where they
    /// want the same descriptors.
    #[allow(clippy::too_many_arguments)]
    fn discover_shared(
        shared: &Arc<Shared>,
        owner: &Device,
        scratch: &mut Scratch,
        title_frame: u64,
        commands: &[&Command],
        frame: u64,
        images: &mut descriptors::BatchImages,
        copies: &mut crate::copy_backing::Batch,
        skip: &BTreeSet<usize>,
    ) -> Option<bindless::Shared> {
        let order_writes = waits::order_writes();
        let track = crate::copy_backing::enabled();
        let cache = super::super::batch_image_cache_on();
        let fast = crate::live::on(crate::live::Id::Core2FastSlots);
        // Memory the title and the card share is tracked where it is written.
        // `hot` has to see the reads too, now and then.
        let writes_only = fast && !crate::guest::core_memory::hot::wants_reads();
        let tracked = |flags: u8| track && !(writes_only && flags & descriptors::OBS_FLAG_PLAIN != 0);
        copies.note_core_writes_only(writes_only);
        let mut lap = super::reuse::on().then(Instant::now);
        let mut out = std::mem::take(&mut scratch.out);
        out.begin(fast);
        out.ring.begin(&shared.gpu, frame);
        out.seen = super::reuse::Seen::new(title_frame);
        let mut changed = 0;
        let by_page = scratch.statics.paged() && crate::live::on(crate::live::Id::Core2SlotMasks);
        // How many slots before its turn the memory of one is asked for.
        let ahead = crate::live::int(crate::live::Id::Core2SlotsAhead).max(0) as usize;
        let mut last: Option<(&[u64], [&Reach; 2])> = None;
        // Now and then the tables are let go of, for who needs them alone.
        let chunk = Some(super::super::discovery_chunk()).filter(|&chunk| chunk != 0).unwrap_or(usize::MAX);
        for (part, some) in commands.chunks(chunk).enumerate() {
            let tables = descriptors::shared(&owner.views);
            let mut cursor = descriptors::Cursor::new(&tables, owner, &mut out);
            for (offset, &command) in some.iter().enumerate() {
                let index = part * chunk + offset;
                if skip.contains(&index) {
                    continue;
                }
                copies.set_command(Some(index));
                let lists = match command {
                    Command::NativeDispatch(d) => {
                        d.track_copy_roots(copies);
                        (d.static_sync_handles(), [d.dynamic_sync_handles(), d.copy_write_handles()])
                    }
                    Command::NativeDraw(d) => {
                        d.track_copy_roots(copies);
                        (d.static_sync_handles(), [d.dynamic_sync_handles(), d.copy_write_handles()])
                    }
                    _ => continue,
                };
                if last == Some(lists) {
                    continue;
                }
                last = Some(lists);
                let (statics, [dynamics, writes]) = lists;
                if by_page {
                    scratch.note_writes_by_page(writes, index);
                    for (name, mask) in slots::by_page(statics) {
                        let new = scratch.statics.note_all(name, mask, index);
                        if new == 0 {
                            continue;
                        }
                        let earlier = if scratch.dynamics.is_empty() { 0 } else { scratch.dynamics.named(name) & new };
                        for at in slots::slots_in(name, earlier) {
                            if let Some(first) = scratch.dynamics.remove(at) {
                                scratch.statics.set(at, first);
                            }
                        }
                        let mut coming = slots::slots_in(name, if ahead == 0 { 0 } else { new });
                        coming.by_ref().take(ahead).for_each(|at| cursor.ahead(at));
                        for at in slots::slots_in(name, new) {
                            if let Some(at) = coming.next() {
                                cursor.ahead(at);
                            }
                            let Some((meta, view)) = cursor.sync(at, false) else { continue };
                            scratch.note_static(at, meta, view, order_writes, tracked(meta.1), frame, |view| {
                                if cache {
                                    images.views.insert(at, view.clone());
                                }
                            });
                        }
                    }
                    scratch.note_reachable_by_page(dynamics, index);
                    continue;
                }
                scratch.note_writes(writes, index);
                // Most were named before in the segment, and are not looked at.
                let coming = |at: Option<&u64>, statics: &slots::Slots, cursor: &descriptors::Cursor<'_>| {
                    if let Some(&at) = at.filter(|&&at| !statics.has(at)) {
                        cursor.ahead(at);
                    }
                };
                for at in &statics[..ahead.min(statics.len())] {
                    coming(Some(at), &scratch.statics, &cursor);
                }
                for (place, &at) in statics.iter().enumerate() {
                    if ahead != 0 {
                        coming(statics.get(place + ahead), &scratch.statics, &cursor);
                    }
                    if !scratch.statics.note(at, index) {
                        continue;
                    }
                    if !scratch.dynamics.is_empty()
                        && let Some(first) = scratch.dynamics.remove(at)
                    {
                        scratch.statics.set(at, first);
                    }
                    let Some((meta, view)) = cursor.sync(at, false) else { continue };
                    scratch.note_static(at, meta, view, order_writes, tracked(meta.1), frame, |view| {
                        if cache {
                            images.views.insert(at, view.clone());
                        }
                    });
                }
                scratch.note_reachable(dynamics, index);
            }
            changed += cursor.changed;
        }
        shared.stats.lap_if(super::Part::Known, &mut lap);
        let export_on = writeback::core2_export_enabled();
        let wake_targets = crate::live::on(crate::live::Id::TargetsWakeUsed);
        let reachable = std::mem::take(&mut scratch.reachable);
        for slots in reachable.chunks(4096) {
            let tables = descriptors::shared(&owner.views);
            let mut cursor = descriptors::Cursor::new(&tables, owner, &mut out);
            for (place, &at) in slots.iter().enumerate() {
                if ahead != 0
                    && let Some(&at) = slots.get(place + ahead)
                {
                    cursor.ahead(at);
                }
                // A later command may be known to use it.
                if scratch.dynamics.has(at) {
                    let synced = cursor.sync(at, true);
                    if let Some(((descriptors::OBS_KIND_IMAGE, flags, _), Some(view))) = synced {
                        if wake_targets {
                            wake_guest_image(view);
                        }
                        if export_on
                            && flags & descriptors::OBS_FLAG_WRITABLE != 0
                            && writeback::core2_export_candidate(view)
                        {
                            scratch.export_views.push(view.clone());
                        }
                    }
                    let meta = synced.map(|(meta, _)| meta);
                    let track = tracked(meta.map_or(0, |(_, flags, _)| flags));
                    scratch.note_dynamic(at, &descriptors::Tables::dynamic_meta(meta, order_writes, track));
                }
            }
            changed += cursor.changed;
        }
        scratch.reachable = reachable;
        out.end();
        shared.stats.lap_if(super::Part::Indexed, &mut lap);
        if let Some(seen) = out.seen.take() {
            seen.count();
        }
        scratch.out = out;
        shared.stats.synced.fetch_add(changed as u64, Ordering::Relaxed);
        let tables = descriptors::shared(&owner.views);
        if track {
            for &(at, global) in &scratch.copy_candidates {
                let first = scratch.statics.get(at).or_else(|| scratch.dynamics.get(at));
                let write = scratch.writes.get(at);
                copies.set_commands(first, write);
                if global != u32::MAX {
                    tables.track_copy_global(global, write.is_some(), copies);
                } else {
                    tables.track_copy_slot(at, write.is_some(), copies);
                }
            }
            copies.note_discovery(commands.len(), scratch.statics.len(), scratch.dynamics.len());
        }
        copies.clear_command();
        shared.stats.lap_if(super::Part::Track, &mut lap);
        cache.then(|| tables.bindless.as_ref().map(|b| b.shared.clone())).flatten()
    }

    /// Gives every sampled texture without an image one. What goes into it
    /// is recorded at submit.
    fn materialize_absent(&mut self, frame: u64) {
        if self.scratch.absent.is_empty() {
            return;
        }
        let mut rebinds = super::refresh::Rebinds::new(self.owner);
        for view in self.scratch.absent.drain(..) {
            // One that fails keeps its placeholder, and the next segment tries again.
            let _ = super::refresh::materialize(self.owner, &view, frame, false, super::refresh::By::Recorder, &mut rebinds);
            if let Some(texture) = &view.placed
                && view.is_resident()
            {
                super::defer_refresh(texture, Some(&view));
            }
        }
        rebinds.finish();
    }
}

/// Textures the commands copy from. A write of title memory ends the body
/// when a texture is made from it, so they have to exist before the first
/// command is recorded.
fn copied_textures(commands: &[&Command]) -> Vec<Arc<placed::Texture>> {
    commands
        .iter()
        .filter_map(|command| match command {
            Command::TextureTransfer(transfer) if !transfer.upload => Some(&transfer.image),
            Command::ImageCopy(copy) => Some(&copy.src),
            _ => None,
        })
        .filter(|source| !source.is_guest_gpu_written())
        .filter_map(descriptors::guest_texture)
        .collect()
}

fn copy_error(error: anyhow::Error) -> anyhow::Error {
    if crate::copy_backing::is_submission_boundary(&error) {
        error
    } else {
        crate::guest::copy_error(error)
    }
}

struct Handles {
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    timestamps: vk::QueryPool,
}

/// A command buffer being recorded.
struct Body<'a> {
    stats: &'a super::Stats,
    lane: usize,
    number: u64,
    cut: &'static str,
    frame: u64,
    cached_images: Option<&'a descriptors::BatchImages>,
    cached_records: Option<&'a bindless::Shared>,
    slot: Handles,
    trace: checkpoints::Trace,
    profile: Option<world_profile::BatchRecorder>,
    mesh_indirect: Option<indirect::MeshSnapshot>,
    /// Shaders of the segment may write memory a texture is made from.
    feeds: bool,
    ends_at_store: bool,
    written: Vec<Ref<Resource>>,
    has_native: bool,
    native: Vec<pipeline::RecordedNative>,
    dispatched: Vec<pipeline::RecordedDispatch>,
    drawn: Vec<graphics::DrawKeep>,
    title_writes: Vec<TitleWrite>,
    memory_writes: Vec<(u64, u64)>,
    story: Vec<crate::guest::page_story::Written>,
    host_ops: Vec<DeferredCpuOp>,
    views: Vec<BufferView>,
    buffers: Vec<Arc<Buffer>>,
    export_targets: Vec<(Ref<Resource>, Arc<crate::image::Image>, Option<Arc<placed::Texture>>)>,
    exported: bool,
    writebacks: Vec<writeback::ImageWrite>,
    /// Title times taken from the slot's query pool.
    times: u32,
    draws: u32,
    mesh_draws: u32,
    dispatches: u32,
}

/// Which shader stages of the command just recorded wrote memory.
#[derive(Default)]
struct Wrote {
    compute: bool,
    graphics: bool,
}

impl Body<'_> {
    unsafe fn record(
        &mut self,
        owner: &Device,
        recording: &mut Recording<'_>,
        scratch: &mut Scratch,
        commands: &[&Command],
        skip: &BTreeSet<usize>,
    ) -> Result<usize> {
        use super::super as direct;
        let gpu = &owner.gpu;
        let d = &gpu.device;
        let cmd = self.slot.cmd;
        let times = self.slot.timestamps;
        let order_writes = waits::order_writes();
        let strict = direct::sync_shader_buffers_strict();
        let mut used = commands.len();
        unsafe {
            d.reset_command_pool(self.slot.pool, vk::CommandPoolResetFlags::empty())
                .context("reset recorder command pool")?;
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .context("begin segment")?;
            full_barrier(d, cmd);
            d.cmd_reset_query_pool(cmd, times, 0, self.trace.reset_count(commands.len()));
            if commands.iter().any(|c| {
                matches!(c, Command::Write { value: Written::GpuTimestamp, .. })
                    || matches!(c, Command::ResolveQueries(q) if matches!(q.value, Written::GpuTimestamp))
            }) {
                d.cmd_reset_query_pool(cmd, times, direct::first_title_time(), direct::TITLE_TIMES as u32);
            }
            let start_stage = if crate::live::on(crate::live::Id::SegmentEndLight) {
                S::TOP_OF_PIPE
            } else {
                S::ALL_COMMANDS
            };
            d.cmd_write_timestamp2(cmd, start_stage, times, 0);
            self.profile = world_profile::BatchRecorder::begin(gpu, d, cmd, self.frame);
            if self.profile.as_ref().is_some_and(world_profile::BatchRecorder::dumps)
                && crate::live::on(crate::live::Id::DepthScratchTrace)
            {
                recording.depth_trace_batch = Some(self.number);
            }
        }

        let mut pass: Vec<&graphics::native::NativeDraw> = Vec::new();
        let batch_guard = indirect_guard::batch_indirect_guard() && indirect_guard::enabled();
        let fog_together = indirect_guard::fog_together();
        recording.compute_bind_reuse = crate::live::on(crate::live::Id::ComputeBindReuse);
        let mut preguarded: std::collections::VecDeque<(usize, super::super::indirect::Inputs, Arc<Buffer>, u64, bool)> =
            std::collections::VecDeque::new();
        let mut preguard_until: usize = 0;
        let mut intra_barrier_at: Option<usize> = None;
        let mut graphics_active = false;
        // Segment opened with `full_barrier(d, cmd)` above.
        let mut after_full_barrier = true;
        let track_sync = crate::live::on(crate::live::Id::SyncElideDisjoint);
        let mut sync_prior = super::sync_track::AccessSet::default();
        let mut commands_left = commands.iter().copied().enumerate().peekable();
        while let Some((index, command)) = commands_left.next() {
            if skip.contains(&index) {
                continue;
            }
            #[cfg(test)]
            super::tests::trace(self.lane, command);
            recording.copies.set_command(Some(index));
            // Title barriers preserve bindings. Other commands may run helper
            // pipelines or push to ALL stages, including compute.
            if recording.compute_bind_reuse
                && !matches!(command, Command::NativeDispatch(_) | Command::PipelineSync(_))
            {
                recording.invalidate_compute_state();
            }
            let mut wrote = Wrote::default();
            // The rest needs a body of its own: a refresh or the CPU comes
            // between.
            let mut end = false;
            unsafe {
                match command {
                    Command::Copy(copy) => {
                        if !self.copy(owner, recording, copy)? {
                            continue;
                        }
                        after_full_barrier = false;
                        if track_sync {
                            super::sync_track::collect_command(owner, command, &mut sync_prior);
                        }
                        if let Some(address) = copy.dst.guest_address() {
                            let address = address + copy.dst_offset;
                            self.memory_writes.push((address, copy.size));
                            mesh::segment_writes(address, copy.size);
                            end = feeds_texture(address, copy.size);
                        }
                        self.mark(d, world_profile::OpKind::Copy, "buffer copy", 1);
                    }
                    Command::PipelineSync(scope) => {
                        let mut scope = *scope;
                        if direct::fold_uav_barriers() {
                            while let Some(&(_, Command::PipelineSync(next))) = commands_left.peek() {
                                scope = scope.fold_next(*next);
                                commands_left.next();
                            }
                        }
                        let hidden_depth = waits::take_hidden_depth_write();
                        if crate::live::on(crate::live::Id::ElideRedundantSync)
                            && !hidden_depth
                            && (after_full_barrier
                                || (scope.is_read_only_transition() && !direct::sync_scope::narrow_barriers()))
                        {
                            continue;
                        }
                        if track_sync && !hidden_depth && !waits::is_aside() {
                            let next_idx = commands_left.peek().map_or(commands.len(), |&(at, _)| at);
                            if matches!(
                                super::sync_track::decide(owner, &sync_prior, commands, next_idx, skip),
                                super::sync_track::Decision::ElideTrailing
                                    | super::sync_track::Decision::ElideClean
                                    | super::sync_track::Decision::ElideDisjoint
                            ) {
                                continue;
                            }
                        }
                        let mut label = "pipeline barrier";
                        if !direct::sync_scope::narrow_barriers() || hidden_depth || waits::is_aside() {
                            let dependency = title_dependency(
                                crate::live::on(crate::live::Id::ComputeBarrierSrc),
                                graphics_active,
                                hidden_depth,
                            );
                            if dependency[0].src_stage_mask != S::ALL_COMMANDS {
                                label = "compute source barrier";
                            }
                            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(dependency));
                            waits::settled();
                            graphics_active = false;
                            after_full_barrier = dependency[0].src_stage_mask == S::ALL_COMMANDS;
                            if track_sync && after_full_barrier {
                                sync_prior.clear();
                            }
                        } else {
                            let effective = scope.narrow_for_segment(graphics_active);
                            if effective.full {
                                full_barrier(d, cmd);
                                waits::settled();
                                graphics_active = false;
                                after_full_barrier = true;
                                if track_sync {
                                    sync_prior.clear();
                                }
                            } else {
                                let barriers = [effective.to_vk_barrier()];
                                d.cmd_pipeline_barrier2(
                                    cmd,
                                    &vk::DependencyInfo::default().memory_barriers(&barriers),
                                );
                                if effective.settles_transfers() {
                                    waits::settled();
                                }
                                after_full_barrier = false;
                            }
                        }
                        self.stats.syncs.fetch_add(1, Ordering::Relaxed);
                        self.mark(d, world_profile::OpKind::Other, label, 1);
                    }
                    Command::TextureTransfer(transfer) => {
                        if !transfer.authorized() {
                            continue;
                        }
                        if !transfer.upload {
                            let source = transfer::prepare_guest_source(
                                &transfer.image,
                                cmd,
                                recording,
                                &mut scratch.initialized,
                            );
                            if crate::guest::skip_failed_import(source, "CopyTextureRegion source")?.is_none() {
                                continue;
                            }
                        }
                        let image = transfer.image.image().context("texture copy lost its image")?;
                        recording.note_image(image.image);
                        let outcome = transfer.record(recording, d, cmd, true, true);
                        let Some((buffer, _)) =
                            crate::guest::skip_failed_import(outcome, "CopyTextureRegion footprint")?
                        else {
                            continue;
                        };
                        self.views.push(buffer);
                        after_full_barrier = false;
                        if track_sync {
                            super::sync_track::collect_command(owner, command, &mut sync_prior);
                        }
                        if !transfer.upload && let Some(range) = transfer.guest_buffer_range() {
                            use crate::guest::core_memory::hot;
                            hot::written(range.start, range.end, hot::Cause::Card);
                        }
                        if transfer.upload {
                            if writeback::core2_export_resource(&transfer.image) {
                                self.export_targets.push((transfer.image.clone(), image.clone(), None));
                            }
                            self.written.push(transfer.image.clone());
                            waits::note_transfer(image.image);
                        } else if crate::live::on(crate::live::Id::Core2MarkReadbacks)
                            && let Some(range) = transfer.guest_buffer_range()
                        {
                            // The title samples such memory as a texture of
                            // its own: how a frame hands its picture to the next.
                            let bytes = range.end - range.start;
                            self.memory_writes.push((range.start, bytes));
                            mesh::segment_writes(range.start, bytes);
                            end = feeds_texture(range.start, bytes);
                            self.stats.readbacks.fetch_add(1, Ordering::Relaxed);
                            self.stats.readback_feeds.fetch_add(u64::from(end), Ordering::Relaxed);
                        }
                        let label = if transfer.upload { "texture upload" } else { "texture readback" };
                        self.mark(d, world_profile::OpKind::Copy, label, 1);
                    }
                    Command::ImageCopy(copy) => {
                        let source =
                            transfer::prepare_guest_source(&copy.src, cmd, recording, &mut scratch.initialized);
                        if crate::guest::skip_failed_import(source, "image copy source")?.is_none() {
                            continue;
                        }
                        copy.record(d, cmd, recording, &mut scratch.initialized)?;
                        after_full_barrier = false;
                        if track_sync {
                            super::sync_track::collect_command(owner, command, &mut sync_prior);
                        }
                        if let Some(image) = copy.src.image()
                            && image.format == vk::Format::A2B10G10R10_UNORM_PACK32
                            && image.extent.width >= 1000
                            && direct::value_diag::wants("full-image-copy")
                        {
                            let taken = std::iter::once((false, image)).chain(copy.dst.image().map(|i| (true, i))).collect();
                            direct::value_diag::record(gpu, d, cmd, "full-image-copy", self.frame, taken);
                        }
                        if let Some(image) = copy.dst.image() {
                            if writeback::core2_export_resource(&copy.dst) {
                                self.export_targets.push((copy.dst.clone(), image.clone(), None));
                            }
                            waits::note_transfer(image.image);
                        }
                        self.written.push(copy.dst.clone());
                        self.mark(d, world_profile::OpKind::Copy, "image copy", 1);
                    }
                    Command::ClearDepth { target, value, aspects } => {
                        let image = target.image();
                        target.resource.touch_attachment(Some(image));
                        scratch.initialized.insert(image.image);
                        let needs_barrier =
                            !(crate::live::on(crate::live::Id::ElideRedundantSync) && after_full_barrier);
                        image.clear_depth_with_barrier(
                            cmd,
                            *value,
                            target.range.aspect_mask(*aspects),
                            true,
                            needs_barrier,
                        );
                        waits::note_transfer(image.image);
                        self.written.push(target.resource.clone());
                        after_full_barrier = false;
                        if track_sync {
                            sync_prior.add_write_image(image.image);
                        }
                        self.mark(d, world_profile::OpKind::Clear, "depth clear", 1);
                    }
                    Command::Clear { target, value } => {
                        if crate::live::on(crate::live::Id::ClearBatch) {
                            let mut clears: Vec<(&descriptors::Attachment, [f32; 4])> =
                                Vec::with_capacity(8);
                            clears.push((target.as_ref(), *value));
                            while clears.len() < 8 {
                                let Some(&(at, next_cmd)) = commands_left.peek() else { break };
                                if skip.contains(&at) {
                                    commands_left.next();
                                    continue;
                                }
                                let Command::Clear { target: next_t, value: next_v } = next_cmd else {
                                    break;
                                };
                                if next_t.extent != target.extent
                                    || next_t.range.layer_count != target.range.layer_count
                                    || next_t.image().samples != target.image().samples
                                    || clears.iter().any(|(prev, _)| prev.image().image == next_t.image().image)
                                {
                                    break;
                                }
                                #[cfg(test)]
                                super::tests::trace(self.lane, commands[at]);
                                clears.push((next_t.as_ref(), *next_v));
                                commands_left.next();
                            }
                            for &(t, _) in &clears {
                                t.resource.touch_attachment(Some(t.image()));
                                scratch.initialized.insert(t.image().image);
                                if track_sync {
                                    sync_prior.add_write_image(t.image().image);
                                }
                                if writeback::core2_export_resource(&t.resource) {
                                    self.export_targets.push((t.resource.clone(), t.image_arc().clone(), None));
                                }
                                self.written.push(t.resource.clone());
                            }
                            descriptors::Attachment::clear_colors(cmd, &clears, true);
                            after_full_barrier = false;
                            self.mark(d, world_profile::OpKind::Clear, "color clear", clears.len() as u32);
                        } else {
                            target.resource.touch_attachment(Some(target.image()));
                            scratch.initialized.insert(target.image().image);
                            if track_sync {
                                sync_prior.add_write_image(target.image().image);
                            }
                            target.clear_color(cmd, *value, true);
                            if writeback::core2_export_resource(&target.resource) {
                                self.export_targets.push((target.resource.clone(), target.image_arc().clone(), None));
                            }
                            self.written.push(target.resource.clone());
                            after_full_barrier = false;
                            self.mark(d, world_profile::OpKind::Clear, "color clear", 1);
                        }
                    }
                    Command::Dispatch(dispatch) => {
                        self.dispatched.push(dispatch.record(d, cmd, recording, &mut scratch.initialized)?);
                        after_full_barrier = false;
                        if track_sync {
                            sync_prior.mark_unknown();
                        }
                        self.mark(d, world_profile::OpKind::Compute, "qualified dispatch", 1);
                    }
                    Command::NativeDispatch(dispatch) => {
                        let fog = |d: &crate::direct::pipeline::NativeDispatch| fog_together && indirect_guard::fog_step(d.shader_name());
                        let is_fog = fog(dispatch);
                        let pre = if batch_guard || is_fog {
                            if intra_barrier_at == Some(index) {
                                intra_barrier_at = None;
                                barrier(
                                    d,
                                    cmd,
                                    (S::COMPUTE_SHADER, crate::gpu::SHADER_WRITES),
                                    (S::COMPUTE_SHADER, A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE),
                                );
                            }
                            // An entry whose dispatch was left out must not hold up the ones after it.
                            while preguarded.front().is_some_and(|e| e.0 < index) {
                                preguarded.pop_front();
                            }
                            if index >= preguard_until {
                                let mut ops = Vec::new();
                                for (offset, &next_cmd) in commands[index..].iter().enumerate() {
                                    let ci = index + offset;
                                    if skip.contains(&ci) {
                                        ops.push(indirect_guard::GuardPlanOp::Dispatch {
                                            cmd_index: ci,
                                            may_write: false,
                                            write_ranges: Vec::new(),
                                            indirect_arg: None,
                                            must_break: false,
                                        });
                                        continue;
                                    }
                                    // Only repeats of this one shader overlap, and the steps of the fog.
                                    let nd = match next_cmd {
                                        Command::NativeDispatch(nd)
                                            if offset == 0
                                                || (batch_guard && nd.shader_name() == dispatch.shader_name())
                                                || (is_fog && fog(nd)) => nd,
                                        _ => {
                                            ops.push(indirect_guard::GuardPlanOp::BarrierOrOther);
                                            break;
                                        }
                                    };
                                    let mut write_ranges = Vec::new();
                                    if nd.may_write_shader_memory() {
                                        nd.writable_root_ranges(&mut write_ranges);
                                    }
                                    let can_batch = nd.can_batch_indirect_guard(self.profile.as_ref(), is_fog);
                                    let indirect_arg = if can_batch {
                                        nd.single_indirect_batch().map(|b| {
                                            let start = b.arguments.guest_address().map_or(0, |a| a.saturating_add(b.offset));
                                            (start, start.saturating_add(b.bytes()))
                                        })
                                    } else {
                                        None
                                    };
                                    let must_break = !can_batch
                                        || (nd.indirect_batch().is_some() && nd.single_indirect_batch().is_none());
                                    ops.push(indirect_guard::GuardPlanOp::Dispatch {
                                        cmd_index: ci,
                                        may_write: nd.may_write_shader_memory(),
                                        write_ranges,
                                        indirect_arg,
                                        must_break,
                                    });
                                }
                                let plan = indirect_guard::plan_indirect_guard_run(&ops, order_writes, self.feeds);
                                preguard_until = index + plan.run_end.max(1);
                                if plan.intra_raw_break {
                                    intra_barrier_at = Some(index + plan.run_end);
                                }
                                if plan.batch_cmds.len() >= 2 {
                                    let mut resolved = Vec::with_capacity(plan.batch_cmds.len());
                                    for &ci in &plan.batch_cmds {
                                        let Command::NativeDispatch(nd) = commands[ci] else { continue };
                                        let Some(batch) = nd.single_indirect_batch() else { continue };
                                        let Ok(inputs) = batch.resolve() else { continue };
                                        let Ok(src_addr) = inputs.raw_source() else { continue };
                                        recording.copies.set_command(Some(ci));
                                        if inputs.reads(recording, true).is_err() {
                                            continue;
                                        }
                                        let copy_id = inputs.arguments.backing.copy_id;
                                        let guest = crate::copy_backing::cpu_address(copy_id)
                                            .and_then(|at| at.checked_add(inputs.arguments.offset));
                                        resolved.push((ci, inputs, src_addr, guest, copy_id, batch.offset, nd.shader_name(), nd.pack64_now()));
                                    }
                                    recording.copies.set_command(Some(index));
                                    if !resolved.is_empty() {
                                        let items: Vec<_> = resolved
                                            .iter()
                                            .map(|&(_, _, src_addr, guest, copy_id, off, label, halve_x)| {
                                                (src_addr, guest, copy_id, off, label, halve_x)
                                            })
                                            .collect();
                                        let (staging, base_off) = indirect_guard::record_indirect_dispatch_batch(
                                            owner, d, cmd, &items,
                                        )?;
                                        recording.invalidate_compute_state();
                                        self.mark(
                                            d,
                                            world_profile::OpKind::Other,
                                            "indirect guard batch",
                                            items.len() as u32,
                                        );
                                        for (slot, (ci, inputs, _, _, _, _, _, halved)) in resolved.into_iter().enumerate() {
                                            preguarded.push_back((
                                                ci,
                                                inputs,
                                                staging.clone(),
                                                base_off + (slot as u64) * 16,
                                                halved,
                                            ));
                                        }
                                    }
                                }
                            }
                            if preguarded.front().is_some_and(|e| e.0 == index) {
                                preguarded.pop_front().map(|(_, inputs, staging, off, halved)| (inputs, staging, off, halved))
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        recording.sparks_follow = dispatch.lights_particles()
                            && direct::ambient::sparks_go_on(
                                (index + 1..commands.len())
                                    .filter(|at| !skip.contains(at))
                                    .map(|at| direct::ambient::Next::of(commands[at])),
                            );
                        let outcome = dispatch.record_with_preguarded(
                            d,
                            cmd,
                            recording,
                            &mut scratch.initialized,
                            self.frame,
                            self.cached_images,
                            self.cached_records,
                            self.profile.as_mut(),
                            pre,
                        );
                        let Some(done) =
                            crate::guest::skip_failed_import(outcome, "indirect dispatch arguments")?
                        else {
                            continue;
                        };
                        dispatch.trace_direct_writes(index);
                        if crate::guest::page_story::on() {
                            dispatch.story(&mut self.story);
                        }
                        wrote.compute = !direct::precise_shader_barriers() || dispatch.may_write_shader_memory();
                        end = self.feeds && dispatch.may_write_shader_memory();
                        self.dispatches += 1;
                        self.has_native = true;
                        if !(crate::live::on(crate::live::Id::FastDispatchPrep) && done.is_noop()) {
                            self.native.push(done);
                        }
                        after_full_barrier = false;
                        if track_sync {
                            super::sync_track::collect_command(owner, command, &mut sync_prior);
                        }
                        if let Some(profile) = &mut self.profile {
                            profile.mark_shader(
                                d,
                                cmd,
                                world_profile::OpKind::Compute,
                                dispatch.program_key(),
                                dispatch.shader_name(),
                                1,
                            );
                        }
                    }
                    Command::NativeDraw(first) => {
                        pass.clear();
                        scratch.pass_indices.clear();
                        pass.push(first);
                        scratch.pass_indices.push(index);
                        if needs_storage_dependency(scratch, order_writes, first) {
                            pass_stats::split("storage_first");
                        } else {
                            let max_pass_staging = graphics::native::max_pass_staging();
                            let mut staging = first.indirect_staging_bytes();
                            while let Some(&(at, command)) = commands_left.peek() {
                                if skip.contains(&at) {
                                    commands_left.next();
                                    continue;
                                }
                                let Command::NativeDraw(next) = command else {
                                    pass_stats::split(ends_pass(command));
                                    break;
                                };
                                staging = staging.saturating_add(next.indirect_staging_bytes());
                                let split = first.pass_split(next).or_else(|| {
                                    if needs_storage_dependency(scratch, order_writes, next) {
                                        Some("storage")
                                    } else {
                                        (staging > max_pass_staging).then_some("staging")
                                    }
                                });
                                if let Some(reason) = split {
                                    pass_stats::split(reason);
                                    break;
                                }
                                #[cfg(test)]
                                super::tests::trace(self.lane, commands[at]);
                                pass.push(next);
                                scratch.pass_indices.push(at);
                                commands_left.next();
                            }
                        }
                        pass_stats::pass(pass.len());
                        let first = {
                            let mode = crate::live::int(crate::live::Id::GroupDraws);
                            graphics::group::group(mode, self.frame, &mut pass, &mut scratch.pass_indices);
                            pass[0]
                        };
                        let outcome = graphics::native::NativeDraw::record_pass_profiled(
                            cmd,
                            recording,
                            &mut scratch.initialized,
                            self.frame,
                            &pass,
                            &scratch.pass_indices,
                            &mut self.mesh_indirect,
                            indirect::Submission {
                                batch: self.number,
                                lane: self.lane,
                                sequence: self.number,
                                cut: self.cut,
                            },
                            self.cached_images,
                            self.cached_records,
                            self.profile.as_mut(),
                        );
                        let Some((images, meshes)) =
                            crate::guest::skip_failed_import(outcome, "indirect draw arguments")?
                        else {
                            continue;
                        };
                        self.draws += pass.len() as u32;
                        self.mesh_draws += meshes.len() as u32;
                        graphics_active = true;
                        after_full_barrier = false;
                        for target in first.targets() {
                            target.resource.touch_attachment(Some(target.image()));
                        }
                        if track_sync {
                            for draw in &pass {
                                super::sync_track::collect_native_draw(owner, draw, &mut sync_prior);
                            }
                        }
                        if strict || images.has_written() || pass.iter().any(|draw| draw.may_write_shader_memory()) {
                            wrote.graphics = true;
                            wrote.compute = !meshes.is_empty();
                        }
                        if writeback::core2_export_enabled() {
                            for target in first.targets() {
                                if writeback::core2_export_resource(&target.resource) {
                                    self.export_targets.push((
                                        target.resource.clone(),
                                        target.image_arc().clone(),
                                        None,
                                    ));
                                }
                            }
                        }
                        self.written.extend(first.targets().map(|target| target.resource.clone()));
                        self.has_native = true;
                        let done = pipeline::RecordedNative::from_pass(images, meshes);
                        if !(crate::live::on(crate::live::Id::FastDispatchPrep) && done.is_noop()) {
                            self.native.push(done);
                        }
                    }
                    Command::Draw(first) => {
                        let mut draws = vec![first.as_ref()];
                        while let Some((_, Command::Draw(next))) = commands_left.peek()
                            && first.shares_pass(next)
                        {
                            draws.push(next.as_ref());
                            commands_left.next();
                        }
                        let count = draws.len();
                        self.written.extend(first.outputs().cloned());
                        let drawn =
                            graphics::Draw::record_pass(cmd, recording, &mut scratch.initialized, draws)?;
                        self.drawn.extend(drawn.into_iter().map(graphics::BoundDraw::keep));
                        graphics_active = true;
                        after_full_barrier = false;
                        if track_sync {
                            sync_prior.mark_unknown();
                        }
                        self.mark(d, world_profile::OpKind::Draw, "qualified draw", count as u32);
                    }
                    Command::ResolveQueries(query) => {
                        if !super::trace::queries() && query.cpu_address().is_some() {
                            continue;
                        }
                        let time = matches!(query.value, Written::GpuTimestamp);
                        if time && self.times as usize == direct::TITLE_TIMES {
                            used = index;
                            break;
                        }
                        let buffer =
                            query.dst.buffer_slice_for(query.offset, query.bytes(), "query destination");
                        let Some(buffer) = crate::guest::skip_failed_import(buffer, "ResolveQueryData")? else {
                            continue;
                        };
                        let slot = if time { self.time(d) } else { 0 };
                        before_store(d, cmd);
                        query.record_gpu(recording, d, cmd, times, slot, &buffer)?;
                        after_store(d, cmd);
                        after_full_barrier = false;
                        if track_sync {
                            sync_prior.mark_unknown();
                        }
                        self.views.push(buffer);
                        if let Some(address) = query.dst.guest_address() {
                            self.title_writes.push(TitleWrite {
                                address: address + query.offset,
                                bytes: query.bytes(),
                                value: None,
                                what: "query",
                            });
                        }
                    }
                    Command::Write { address, value, bytes, lease } => {
                        if matches!(value, Written::GpuTimestamp) && self.times as usize == direct::TITLE_TIMES {
                            used = index;
                            break;
                        }
                        let feeds = feeds_texture(*address, *bytes as u64);
                        let ends = super::trace::store_ends(*address, *bytes as u64, true);
                        if feeds || ends {
                            self.export(owner, recording, scratch);
                        }
                        if self.store(owner, scratch, *address, *value, *bytes, lease) {
                            after_full_barrier = false;
                            if track_sync {
                                sync_prior.mark_unknown();
                            }
                            mesh::segment_writes(*address, *bytes as u64);
                            self.ends_at_store = !feeds && ends;
                            end = feeds || ends;
                        } else {
                            self.host_ops.push(DeferredCpuOp::Write {
                                address: *address,
                                value: *value,
                                bytes: *bytes,
                                lease: *lease,
                                is_label: command.label_signal(),
                            });
                            end = true;
                        }
                    }
                    Command::CopyMemory { dst, src, bytes, leases } => {
                        let feeds = feeds_texture(*dst, *bytes as u64);
                        let ends = super::trace::store_ends(*dst, *bytes as u64, true);
                        if feeds || ends {
                            self.export(owner, recording, scratch);
                        }
                        if self.copy_memory(owner, scratch, *dst, *src, *bytes as u64, leases) {
                            after_full_barrier = false;
                            if track_sync {
                                sync_prior.mark_unknown();
                            }
                            mesh::segment_writes(*dst, *bytes as u64);
                            self.ends_at_store = !feeds && ends;
                            end = feeds || ends;
                        } else {
                            self.host_ops.push(DeferredCpuOp::CopyMemory {
                                dst: *dst,
                                src: *src,
                                bytes: *bytes,
                                leases: *leases,
                            });
                            end = true;
                        }
                    }
                    Command::Own(own) => {
                        self.own_memory(owner, own);
                        after_full_barrier = false;
                        if track_sync {
                            sync_prior.mark_unknown();
                        }
                    }
                    Command::Upscale(upscale) => {
                        full_barrier(d, cmd);
                        waits::settled();
                        if upscale.record(gpu, cmd) {
                            self.written.push(upscale.output.clone());
                            self.dispatches += 1;
                        }
                        // The title's images are read in whatever way next.
                        full_barrier(d, cmd);
                        graphics_active = false;
                        after_full_barrier = true;
                        if track_sync {
                            sync_prior.clear();
                        }
                        self.mark(d, world_profile::OpKind::Compute, "fsr", 1);
                    }
                    // Met by a store of this same body: what waits runs after it.
                    Command::WaitValue { .. } => {
                        full_barrier(d, cmd);
                        waits::settled();
                        graphics_active = false;
                        after_full_barrier = true;
                        if track_sync {
                            sync_prior.clear();
                        }
                    }
                    Command::DeferredDraw(_) => {}
                }
                let next = commands_left.peek().map(|&(at, _)| at);
                if order_writes
                    && (wrote.compute || wrote.graphics)
                    && !(direct::precise_shader_barriers()
                        && direct::next_gpu_command_covers_shader_writes(
                            commands,
                            next,
                            wrote.compute,
                            wrote.graphics,
                            strict,
                        ))
                {
                    shader_writes(d, cmd, &wrote, strict);
                }
                let _ = self.trace.mark(d, cmd, times, || checkpoints::command_label(index, command));
                if end && let Some(next) = next {
                    used = next;
                    break;
                }
            }
        }
        unsafe {
            self.export(owner, recording, scratch);
            if let Some(profile) = &mut self.profile {
                profile.close(d, cmd);
            }
            if !crate::live::on(crate::live::Id::SegmentEndLight)
                || !self.memory_writes.is_empty()
                // Shader writes made in place in the title's memory: they join
                // `memory_writes` only once the segment has ended.
                || recording.copies.has_in_place_writes()
                || !self.writebacks.is_empty()
                || !self.host_ops.is_empty()
                || self.exported
                || !self.story.is_empty()
            {
                barrier(d, cmd, (S::ALL_COMMANDS, A::MEMORY_WRITE), (S::HOST, A::HOST_READ));
            } else if !self.title_writes.is_empty() {
                // `before_store` already flushed prior GPU writes to HOST_READ and
                // `after_store` drained after the store; only publish the transfer.
                barrier(d, cmd, (S::ALL_TRANSFER, A::TRANSFER_WRITE), (S::HOST, A::HOST_READ));
            }
            d.cmd_write_timestamp2(cmd, S::ALL_COMMANDS, times, 1);
            d.end_command_buffer(cmd).context("end segment")?;
        }
        Ok(used)
    }

    /// Brings the textures the title's CPU reads back into its memory, once
    /// for the segment: in front of the store it ends at, which says that all
    /// work before it is there.
    unsafe fn export(&mut self, owner: &Device, recording: &mut Recording<'_>, scratch: &Scratch) {
        recording.copies.clear_command();
        if !writeback::core2_export_enabled() || std::mem::replace(&mut self.exported, true) {
            return;
        }
        for view in &scratch.export_views {
            if let Some(image) = view.resident_image() {
                self.export_targets.push((view.resource.clone(), image, view.placed.clone()));
            }
        }
        if self.export_targets.is_empty() {
            return;
        }
        let cmd = self.slot.cmd;
        unsafe {
            full_barrier(&owner.gpu.device, cmd);
            writeback::record_core2_exports(
                owner,
                cmd,
                recording,
                &self.export_targets,
                &scratch.initialized,
                &mut self.writebacks,
                &mut self.memory_writes,
            );
        }
    }

    unsafe fn mark(&mut self, d: &ash::Device, kind: world_profile::OpKind, label: &'static str, count: u32) {
        if let Some(profile) = &mut self.profile {
            unsafe { profile.mark_static(d, self.slot.cmd, kind, label, count) };
        }
    }

    /// Takes the GPU time here; returns its query.
    unsafe fn time(&mut self, d: &ash::Device) -> u32 {
        let query = super::super::first_title_time() + self.times;
        self.times += 1;
        unsafe { d.cmd_write_timestamp2(self.slot.cmd, S::ALL_COMMANDS, self.slot.timestamps, query) };
        query
    }

    /// `CopyBufferRegion`; false when the title's range is gone.
    unsafe fn copy(
        &mut self,
        owner: &Device,
        recording: &mut Recording<'_>,
        copy: &super::super::Copy,
    ) -> Result<bool> {
        if !title_memory::buffer("CopyBufferRegion", &copy.dst, copy.dst_offset, copy.size, copy.dst_lease, true)
            || !title_memory::buffer(
                "CopyBufferRegion source",
                &copy.src,
                copy.src_offset,
                copy.size,
                copy.src_lease,
                false,
            )
        {
            return Ok(false);
        }
        let (source, destination) = if let (Some(src), Some(dst)) = (copy.src.buffer(), copy.dst.buffer()) {
            (src.span(copy.src_offset, copy.size)?, dst.span(copy.dst_offset, copy.size)?)
        } else {
            let views = copy.src.buffer_slice_for(copy.src_offset, copy.size, "buffer copy source").and_then(|src| {
                copy.dst
                    .buffer_slice_for(copy.dst_offset, copy.size, "buffer copy destination")
                    .map(|dst| (src, dst))
            });
            let Some((src, dst)) = crate::guest::skip_failed_import(views, "CopyBufferRegion")? else {
                return Ok(false);
            };
            let spans = (src.span(0, copy.size)?, dst.span(0, copy.size)?);
            self.views.extend([src, dst]);
            spans
        };
        let cmd = self.slot.cmd;
        let result = net_diag::on() && unsafe { net_diag::before_copy(&owner.gpu, cmd) };
        let overlap = title_memory::alias_copy()
            && copy.src.guest_address().zip(copy.dst.guest_address()).is_some_and(|(src, dst)| {
                crate::guest::physical_copy_overlap(src + copy.src_offset, dst + copy.dst_offset, copy.size)
            });
        if overlap {
            let staging = recording.copy_scratch(&owner.gpu, copy.size)?;
            unsafe {
                recording.record(&[
                    Packet::Copy { source, destination: staging },
                    Packet::Copy { source: staging, destination },
                ])
            }?;
        } else {
            unsafe { recording.record(&[Packet::Copy { source, destination }]) }?;
        }
        if result {
            let title = [copy.src.guest_address().map(|at| at + copy.src_offset), copy.dst.guest_address().map(|at| at + copy.dst_offset)];
            unsafe { net_diag::after_copy(&owner.gpu, cmd, [source, destination], title, copy.size) };
        }
        Ok(true)
    }

    /// The buffer the GPU can write `address..+bytes` of the title through,
    /// or `None` when the CPU has to.
    fn writable(
        &mut self,
        owner: &Device,
        scratch: &Scratch,
        address: u64,
        bytes: u64,
        align: u64,
    ) -> Option<(Arc<Buffer>, u64)> {
        let stats = self.stats;
        let heap = scratch.heap_bounds.iter().any(|&(start, end)| address < end && start < address + bytes);
        if heap || crate::copy_backing::overlaps_live_copy(address, bytes) {
            stats.host_memory.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let found = crate::guest::core_memory::resolve_host(&owner.gpu, address, bytes)
            .filter(|(_, offset)| offset.is_multiple_of(align));
        if found.is_none() {
            stats.host_memory.fetch_add(1, Ordering::Relaxed);
        }
        found
    }

    /// A bottom-of-pipe write at its own place in the queue.
    unsafe fn store(
        &mut self,
        owner: &Device,
        scratch: &Scratch,
        address: u64,
        value: Written,
        bytes: usize,
        lease: &crate::guest::AddressLease,
    ) -> bool {
        let len = bytes as u64;
        if super::trace::stores_on_cpu()
            || matches!(value, Written::SystemTimestamp)
            || title_memory::cpu_ranges()
                && !(lease.unchanged() && title_memory::gpu_access(address, len, true))
        {
            return false;
        }
        let Some((buffer, offset)) = self.writable(owner, scratch, address, len, 4) else { return false };
        let d = &owner.gpu.device;
        let cmd = self.slot.cmd;
        let known = match value {
            Written::Value(value) => {
                unsafe {
                    before_store(d, cmd);
                    d.cmd_update_buffer(cmd, buffer.handle, offset, &value.to_le_bytes()[..bytes]);
                }
                Some(value)
            }
            _ => {
                unsafe {
                    before_store(d, cmd);
                    let query = self.time(d);
                    d.cmd_copy_query_pool_results(
                        cmd,
                        self.slot.timestamps,
                        query,
                        1,
                        buffer.handle,
                        offset,
                        8,
                        vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                    );
                }
                None
            }
        };
        unsafe { after_store(d, cmd) };
        self.buffers.push(buffer);
        self.title_writes.push(TitleWrite {
            address,
            bytes: len,
            value: known,
            what: if known.is_some() { "value" } else { "time" },
        });
        true
    }

    /// `CopyMemoryToMemoryX` at its own place in the queue.
    unsafe fn copy_memory(
        &mut self,
        owner: &Device,
        scratch: &Scratch,
        dst: u64,
        src: u64,
        bytes: u64,
        leases: &[crate::guest::AddressLease; 2],
    ) -> bool {
        if bytes == 0 || src == dst {
            return true;
        }
        if super::trace::stores_on_cpu()
            || title_memory::cpu_ranges()
            && !(leases.iter().all(|lease| lease.unchanged())
                && title_memory::gpu_access(dst, bytes, true)
                && title_memory::gpu_access(src, bytes, false))
            || crate::guest::physical_copy_overlap(src, dst, bytes)
        {
            return false;
        }
        let Some((from, from_offset)) = self.writable(owner, scratch, src, bytes, 1) else { return false };
        let Some((to, to_offset)) = self.writable(owner, scratch, dst, bytes, 1) else { return false };
        let d = &owner.gpu.device;
        let cmd = self.slot.cmd;
        unsafe {
            before_store(d, cmd);
            let region = [vk::BufferCopy { src_offset: from_offset, dst_offset: to_offset, size: bytes }];
            d.cmd_copy_buffer(cmd, from.handle, to.handle, &region);
            after_store(d, cmd);
        }
        self.buffers.extend([from, to]);
        self.title_writes.push(TitleWrite { address: dst, bytes, value: None, what: "copy" });
        true
    }

    /// Trees of our own at their place in the queue.
    unsafe fn own_memory(&mut self, owner: &Device, own: &own_memory::Own) {
        let Some(filled) = own.wait() else { return };
        let d = &owner.gpu.device;
        let cmd = self.slot.cmd;
        unsafe {
            before_store(d, cmd);
            for piece in &filled.pieces {
                let (to, offset) = piece.target();
                let region = [vk::BufferCopy { src_offset: piece.from, dst_offset: offset, size: piece.bytes }];
                d.cmd_copy_buffer(cmd, filled.buffer.handle, to.handle, &region);
            }
            after_store(d, cmd);
        }
        self.buffers.push(filled.buffer.clone());
        for piece in &filled.pieces {
            self.buffers.push(piece.target().0.clone());
            piece.is_copied();
        }
    }
}

/// What a pass ends at, for the statistics.
fn ends_pass(command: &Command) -> &'static str {
    match command {
        Command::PipelineSync(_) => "sync",
        Command::Write { .. } | Command::ResolveQueries(_) => "write",
        Command::WaitValue { .. } => "wait",
        Command::NativeDispatch(_) | Command::Dispatch(_) => "dispatch",
        Command::Clear { .. } | Command::ClearDepth { .. } => "clear",
        Command::Copy(_) | Command::CopyMemory { .. } | Command::Own(_) | Command::ImageCopy(_) | Command::TextureTransfer(_) => "copy",
        _ => "other",
    }
}

/// Whether a draw must see (or be seen by) shader writes of the draw before
/// it, so that the two cannot share a render pass.
fn needs_storage_dependency(scratch: &Scratch, order_writes: bool, draw: &graphics::native::NativeDraw) -> bool {
    let uses = |slots: &descriptors::FastSet<u64>| {
        !slots.is_empty()
            && (draw.static_sync_handles().iter().any(|at| slots.contains(at))
                || draw.dynamic_sync_handles().touches(slots))
    };
    if super::super::precise_shader_barriers() && !draw.may_write_shader_memory() {
        return uses(&scratch.depth_uavs);
    }
    (order_writes && draw.has_root_uav())
        || uses(&scratch.depth_uavs)
        || uses(&scratch.storage_images)
        || if crate::copy_backing::enabled() {
            draw.copy_write_handles().touches(&scratch.storage_buffers)
        } else {
            uses(&scratch.storage_buffers)
        }
}

/// After a shader that may write memory: later shaders, indirect arguments,
/// index fetch and copies see it.
unsafe fn shader_writes(d: &ash::Device, cmd: vk::CommandBuffer, wrote: &Wrote, strict: bool) {
    if waits::is_aside() {
        return unsafe { full_barrier(d, cmd) };
    }
    let mut from = S::empty();
    if wrote.compute {
        from |= S::COMPUTE_SHADER;
    }
    if wrote.graphics {
        from |= S::ALL_GRAPHICS;
    }
    let to = if strict {
        (S::ALL_COMMANDS, A::MEMORY_READ | A::MEMORY_WRITE)
    } else {
        (
            S::COMPUTE_SHADER | S::ALL_GRAPHICS | S::DRAW_INDIRECT | S::COPY,
            A::SHADER_READ
                | A::SHADER_STORAGE_WRITE
                | A::INDIRECT_COMMAND_READ
                | A::VERTEX_ATTRIBUTE_READ
                | A::INDEX_READ
                | A::UNIFORM_READ
                | A::TRANSFER_READ
                | A::TRANSFER_WRITE,
        )
    };
    unsafe { barrier(d, cmd, (from, crate::gpu::SHADER_WRITES), to) };
}

/// Why segments end, for the log: how many a frame, their draws and
/// dispatches, and how many have fewer than [`FEW`](cuts::FEW) of them.
pub(super) mod cuts {
    use std::{collections::BTreeMap, sync::Mutex};

    pub(super) const FEW: u32 = 16;

    #[derive(Default)]
    struct Count {
        segments: u64,
        work: u64,
        few: u64,
        none: u64,
    }

    static COUNTS: Mutex<BTreeMap<&str, Count>> = Mutex::new(BTreeMap::new());

    pub(super) fn note(cut: &'static str, work: u32) {
        let mut counts = COUNTS.lock().unwrap_or_else(|e| e.into_inner());
        let count = counts.entry(cut).or_default();
        count.segments += 1;
        count.work += u64::from(work);
        count.few += u64::from(work < FEW);
        count.none += u64::from(work == 0);
    }

    pub(in crate::direct::core2) fn report(frame: u64, frames: f64) {
        let counts = std::mem::take(&mut *COUNTS.lock().unwrap_or_else(|e| e.into_inner()));
        let per = |n: u64| n as f64 / frames;
        let parts: Vec<_> = counts
            .iter()
            .map(|(cut, n)| {
                format!("{cut}={:.1} (work={:.0} few={:.1} none={:.1})", per(n.segments), per(n.work), per(n.few), per(n.none))
            })
            .collect();
        eprintln!("oldwolf core2 cuts per frame | frame={frame} | {} | few: under {FEW} draws and dispatches", parts.join(" "));
    }
}
