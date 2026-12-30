//! Live switches: the speed and correctness A/B levers that used to be read
//! once from the environment (`OnceLock<bool>`), now one table that a run can
//! change in the world without a relaunch.
//!
//! - The hot path reads a switch with one relaxed atomic load ([`on`], [`int`]).
//! - Initial values come from the same `OLDWOLF_*` env vars with the same
//!   defaults as before, so a run with no menu use and no live file behaves
//!   exactly as it did.
//! - What the player picked on the menu's QUALITY page comes back at the next
//!   start: [`init`] reads those rows from the live file, before the title makes
//!   anything. An env var wins over the file. The DEVELOPER switches do not come
//!   back.
//! - Changes come from the HUD menu or from `oldwolf-live.txt` next to the exe
//!   (`OLDWOLF_LIVE_FILE` overrides the path; `NAME=value` lines, polled every
//!   250 ms off the render thread). They are applied at the next frame boundary
//!   and logged once: `oldwolf live switch | name=... value=... frame=...`.
//! - A switch that cannot change after start is startup-only: a change is
//!   logged and refused.
//! - The last 16 changes are kept for fault reports ([`trail_text`]).
//! - A/B runs alternate one switch every N seconds and keep per-side medians.

use std::{
    collections::VecDeque,
    fmt::Write as _,
    path::PathBuf,
    sync::{
        Mutex, Once,
        atomic::{AtomicBool, AtomicI64, AtomicU8, AtomicU64, Ordering::Relaxed},
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(usize)]
pub(crate) enum Id {
    FoldDeltaGather,
    SameCopyNoDrain,
    SameCopyWaw,
    InPlaceNoDrain,
    GpuReadNoDrain,
    FastDiscovery,
    RootResolveCache,
    AsyncRingDepth,
    WaitDiag,
    PassStats,
    FoldHostWrites,
    CopyCheckMemo,
    PreciseShaderBarriers,
    FoldUavBarriers,
    SmartMeshMaxPerSubmit,
    WorldMeshDrawsPerSubmit,
    ReachableLabelProducers,
    DeferGpuOnlyReadback,
    SmartMeshBudget,
    SmartMeshLightMax,
    CoalesceMetWaits,
    ReleaseLocksOnWait,
    CoreScratch,
    CoreHostBarrier,
    CoreRebindWait,
    CoreNullPages,
    CoreZeroPages,
    Core2TitleSync,
    Core2Stores,
    Core2FrameStop,
    Core2RecordLate,
    Core2PlainImages,
    Core2MarkReadbacks,
    Core2ShaderFeeds,
    FrameDump,
    BlackDiag,
    TreeDiag,
    PipeBreak,
    Core2CutFirst,
    Core2FastSlots,
    BatchIndirectGuard,
    HotVram,
    TitleDispatchArgs,
    CoreTexIndex,
    MeshExpandBatch,
    MeshCountLanes,
    ReplayBatch,
    RootRangeEpoch,
    NarrowBarriers,
    Core2ReuseCount,
    FrameUses,
    HotVramFirst,
    HotVramFloor,
    TailsByCount,
    ColdList,
    ImagePoolPack,
    IdleTexturesMib,
    ReadsHere,
    HolesBySize,
    DetileTables,
    Core2SpanRows,
    BindCounts,
    AheadDropsFailed,
    Core2ViewKeys,
    Core2AheadAFrame,
    AheadRest,
    ReadsByLine,
    TailsRest,
    PagesAfterUse,
    RampsFirst,
    WatchByLength,
    BareFirst,
    PlainTexels,
    Core2SlotLane,
    Core2BufferLane,
    MeshPrepShort,
    PollNap,
    Core2SlotPages,
    Core2SpanFirst,
    Core2ViewLists,
    Core2SpanKeep,
    MeshCacheMib,
    Core2TablesOnce,
    TextureRoom,
    Core2ImagesAhead,
    Core2RecordFirst,
    TextureKeep,
    TextureFresh,
    Core2AheadNewest,
    Core2SeenFirst,
    Core2LineItems,
    TextureTails,
    TextureTailsOld,
    BirthsSplit,
    EvictAside,
    TailsFirst,
    Core2FlushPending,
    TextureHeal,
    TextureWritten,
    TextureAtSegment,
    TextureOwnWrites,
    SlotsFar,
    SlotsHold,
    MissingSoft,
    CopiesAside,
    TablesKept,
    CopiesTogether,
    ArmAside,
    CardFed,
    OrderLight,
    HangMarks,
    CopiesReady,
    UnusedWait,
    HeardOnce,
    TitleFirst,
    GreyResolves,
    RaysHit,
    Core2Recorders,
    OctaDiag,
    ValueDiag,
    ComputeBarrierSrc,
    ComputeBindReuse,
    MeshOrder,
    HotVramBig,
    MarksEvery,
    HotVramTold,
    HotVramOwn,
    RangeCache,
    TargetsRest,
    PlainSlots,
    GroupDraws,
    RangeFilter,
    RangeLists,
    DrawChecksOnce,
    SideQueue,
    HotVramRest,
    SlotCarry,
    Core2SlotMasks,
    HotVramSample,
    Core2SlotsAhead,
    SettleTogether,
    Core2SpanTable,
    UnpackFast,
    LookObjects,
    LookTrees,
    LookTreeLevel,
    LookVehicles,
    LookSkyline,
    LookSmall,
    LookLights,
    LookDetailLevel,
    LookCrowd,
    LookTraffic,
    LookAmbient,
    LookAmbientOutside,
    CsPack64,
    HostWriteShort,
    MapShort,
    WatchShared,
    WatchTakes,
    KeyClean,
    Core2TablesGroup,
    RingMirror,
    CopyAgain,
    CopyUnused,
    TailsLookShort,
    StagedTogether,
    WatchAsksPages,
    ListHolds,
    TitleLanes,
    CsPack64Proven,
    UnifiedPass,
    SlotsInPlace,
    WatchByBlock,
    TargetsKept,
    TexSwap,
    LoadsCounted,
    CopiesByPlace,
    TargetsWakeUsed,
    CsPack64Auto,
    ElideRedundantSync,
    ClearBatch,
    SegmentEndLight,
    HotInHoles,
    BindJoined,
    HotBlocks,
    PagesByReader,
    BindClock,
    HotOwnEvery,
    HotOwnGroup,
    ReleasedKept,
    LoadsBehind,
    ReleasedBeside,
    LongFrames,
    NewPagesBeside,
    HotRestGrows,
    HotBesideTextures,
    FogStepsTogether,
    SwapchainImages,
    ReadPagesBeside,
    DepthScratch,
    DepthScratchTrace,
    CompactGuards,
    VramLedger,
    RayDiag,
    GpuWritesKeepOwn,
    OrderLockShort,
    OpusPriority,
    BesideReleaseBatch,
    FastCoreWatch,
    PrioritySafe,
    AheadFirst,
    UnreadPagesBeside,
    LoadReaders,
    FastDispatchPrep,
    CopyStagingSlice,
    TailWatchOnce,
    BindlessSendCoalesce,
    SyncLaneFastFresh,
    UnreadPagesLifetime,
    GroupPageStamps,
    ViewCursor,
    UnmapsLater,
    LoadsKept,
    LoadsAdaptiveReserve,
    TinyCapture,
    BindJoinZeros,
    BesideMainOffload,
    TargetsWakeAttachments,
    SyncElideDisjoint,
    GpuShaderCleanup,
    LoadsOnDisk,
    GameFirst,
    ListSpares,
    GpuShaderOpt,
    RenderScale,
    Core2PacedRecord,
    Core2LightSlots,
    FrameGen,
    Upscaler,
    ShaderNotice,
    Core2DeferDraws,
    NativeDraws,
    AmbientMemory,
    LongestStep,
    MenuLanguage,
    SkyRaysStop,
    MissedReflections,
    RoomReflections,
    SmallAtOnce,
    SparksRoom,
    SparksOpen,
    /// Logo and progress until the title draws its first picture.
    LoadingScreen,
    /// The title's automatic white balance.
    WhiteBalance,
    MemoryByRoom,
}

pub(crate) const COUNT: usize = 255;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Kind {
    /// `default_on`: env `0` turns it off; otherwise env `1` turns it on.
    Bool { default_on: bool },
    /// Parsed as a whole number; `trim` mirrors whether the old reader
    /// trimmed, `clamp` whether it clamped to `min..=max`. Menu steps stay in
    /// `min..=max`.
    Int { default: i64, min: i64, max: i64, step: i64, trim: bool, clamp: bool },
}

pub(crate) struct Def {
    pub(crate) id: Id,
    pub(crate) name: &'static str,
    pub(crate) kind: Kind,
    pub(crate) startup_only: bool,
    pub(crate) desc: &'static str,
}

const fn b(id: Id, name: &'static str, default_on: bool, desc: &'static str) -> Def {
    Def { id, name, kind: Kind::Bool { default_on }, startup_only: false, desc }
}

/// A share of what the console does, in percent (100: the console's own).
const fn share(id: Id, name: &'static str, max: i64, desc: &'static str) -> Def {
    let kind = Kind::Int { default: 100, min: 0, max, step: 25, trim: true, clamp: true };
    Def { id, name, kind, startup_only: false, desc }
}

/// A detail level of the title (-1: the console's own).
const fn level(id: Id, name: &'static str, desc: &'static str) -> Def {
    let kind = Kind::Int { default: -1, min: -1, max: 3, step: 1, trim: true, clamp: true };
    Def { id, name, kind, startup_only: false, desc }
}

pub(crate) static DEFS: [Def; COUNT] = [
    b(Id::FoldDeltaGather, "FOLD_DELTA_GATHER", false,
        "Pack changed tiles in the batch, no gather submit at retire. Risk: wrong tiles if room overflows."),
    b(Id::SameCopyNoDrain, "SAME_COPY_NO_DRAIN", false,
        "Skip drain when a copy only reads what it wrote itself. Base for the next three."),
    b(Id::SameCopyWaw, "SAME_COPY_WAW", false,
        "Skip drain for writes over bytes only this copy writes. Needs SAME_COPY_NO_DRAIN."),
    b(Id::InPlaceNoDrain, "IN_PLACE_NO_DRAIN", false,
        "Skip drain for in-place use after GPU-only writes. Needs SAME_COPY_NO_DRAIN."),
    b(Id::GpuReadNoDrain, "GPU_READ_NO_DRAIN", false,
        "Skip drain for GPU reads covered by the command's own copy. Needs SAME_COPY_NO_DRAIN."),
    b(Id::FastDiscovery, "FAST_DISCOVERY", true,
        "One cached lookup per warm descriptor. Off: old multi-lookup path."),
    b(Id::RootResolveCache, "ROOT_RESOLVE_CACHE", true,
        "Cache root resolution per draw. Off: uncached lookups."),
    Def {
        id: Id::AsyncRingDepth,
        name: "ASYNC_RING_DEPTH",
        kind: Kind::Int { default: 6, min: 1, max: 6, step: 1, trim: true, clamp: true },
        // The ring's slots are made once when the queue is created.
        startup_only: true,
        desc: "Submits in flight on the async ring (1..6). Lower: less latency, more waits.",
    },
    b(Id::WaitDiag, "WAIT_DIAG", true, "Split waits by cause for the TIMING page. Small CPU cost."),
    b(Id::PassStats, "PASS_STATS", false, "Log pass split reasons every 4096 passes."),
    Def {
        id: Id::FoldHostWrites,
        name: "FOLD_HOST_WRITES",
        kind: Kind::Bool { default_on: true },
        // A batch decides folding while it is built and checks the
        // conflicts later; a flip in between would skip the check.
        startup_only: true,
        desc: "Host writes do not end the batch. Off: cut as before (more submits).",
    },
    b(Id::CopyCheckMemo, "COPY_CHECK_MEMO", true, "Memo copy-backing lookups. Off: ask LIVE every time."),
    b(Id::PreciseShaderBarriers, "PRECISE_SHADER_BARRIERS", true,
        "Barriers only after shaders that write memory. Off: unconditional barriers."),
    b(Id::FoldUavBarriers, "FOLD_UAV_BARRIERS", true, "Merge back-to-back UAV barriers."),
    Def {
        id: Id::SmartMeshMaxPerSubmit,
        name: "SMART_MESH_MAX_PER_SUBMIT",
        kind: Kind::Int { default: 512, min: 0, max: 4096, step: 64, trim: true, clamp: false },
        startup_only: false,
        desc: "Mesh draws per submit while loading (0 = no limit).",
    },
    Def {
        id: Id::WorldMeshDrawsPerSubmit,
        name: "WORLD_MESH_DRAWS_PER_SUBMIT",
        kind: Kind::Int { default: 64, min: 0, max: 4096, step: 16, trim: false, clamp: false },
        startup_only: false,
        desc: "World mesh draws per submit (0 = no limit). Higher: fewer submits, later yields.",
    },
    b(Id::ReachableLabelProducers, "REACHABLE_LABEL_PRODUCERS", false,
        "Prioritize only label producers a waiter can reach."),
    Def {
        id: Id::DeferGpuOnlyReadback,
        name: "DEFER_GPU_ONLY_READBACK",
        kind: Kind::Bool { default_on: false },
        // Deferred GPU-only writes live only in the old copy across frames;
        // turning it off mid-run would drop them.
        startup_only: true,
        desc: "Defer readback of GPU-only scratch. Risk: stale CPU view if wrong.",
    },
    b(Id::SmartMeshBudget, "SMART_MESH_BUDGET", true, "Mesh submit budget while loading."),
    Def {
        id: Id::SmartMeshLightMax,
        name: "SMART_MESH_LIGHT_MAX",
        kind: Kind::Int { default: 512, min: 0, max: 4096, step: 64, trim: true, clamp: false },
        startup_only: false,
        desc: "Light mesh draws per submit (0 = no limit).",
    },
    b(Id::CoalesceMetWaits, "COALESCE_MET_WAITS", true, "Merge waits that are already met."),
    b(Id::ReleaseLocksOnWait, "RELEASE_LOCKS_ON_WAIT", true,
        "Drop descriptor/XMem locks across fence waits. Off: legacy lock scope."),
    b(Id::CoreScratch, "CORE_SCRATCH", true,
        "Core memory: pages the title unmaps go to scratch. Off: they keep their last memory."),
    b(Id::CoreHostBarrier, "CORE_HOST_BARRIER", true,
        "Core memory: every batch ends with a GPU-to-host barrier. Off: callers' own barriers only."),
    b(Id::CoreRebindWait, "CORE_REBIND_WAIT", false,
        "Core memory: a rebind of a live page waits on the GPU for all earlier work. Off: binds at once (can not deadlock with label waits)."),
    b(Id::CoreNullPages, "CORE_NULL_PAGES", true,
        "Core memory: pages with no title view stay unbound (reads 0, writes dropped) where the device allows. Off: shared scratch."),
    b(Id::CoreZeroPages, "CORE_ZERO_PAGES", true,
        "Core memory: with CORE_NULL_PAGES, pages with no title view have shared zeros instead of nothing: scalar loads of nothing give 0xDEADBEEF. Off: unbound."),
    b(Id::Core2TitleSync, "CORE2_TITLE_SYNC", true,
        "Core 2: the GPU waits only where the title asks. Off: our own waits after every writer and before every pass."),
    Def {
        id: Id::Core2Stores,
        name: "CORE2_STORES_MODE",
        kind: Kind::Int { default: 1, min: 0, max: 5, step: 1, trim: true, clamp: true },
        startup_only: false,
        desc: "Core 2, title stores: 0 in place on the GPU with all work ordered around them, 1 also end the segment, 2 also empty the GPU, 3 done by the CPU as in the old core, 4 only the value ordered (two pictures in turn), 5 as 1 but only at words some queue waits for.",
    },
    b(Id::Core2FrameStop, "CORE2_FRAME_STOP", false,
        "Core 2, to find a picture fault. On: a frame is off the GPU before the title's next one begins."),
    b(Id::Core2RecordLate, "CORE2_RECORD_LATE", false,
        "Core 2, to find a picture fault. On: commands are recorded only when their queue has got to them."),
    b(Id::Core2PlainImages, "CORE2_PLAIN_IMAGES", false,
        "Core 2, to find a picture fault. On: every command looks its images up by itself."),
    b(Id::Core2MarkReadbacks, "CORE2_MARK_READBACKS", true,
        "Core 2: a texture made from memory the GPU copied an image into is made again. Off: it keeps the picture of an earlier frame."),
    b(Id::Core2ShaderFeeds, "CORE2_SHADER_FEEDS", false,
        "Core 2, to find a picture fault. On: the same for memory a shader may have written."),
    Def {
        id: Id::FrameDump,
        name: "FRAME_DUMP",
        kind: Kind::Int { default: 0, min: 0, max: 9999, step: 1, trim: true, clamp: true },
        startup_only: false,
        desc: "A new number writes the next frame's GPU work, in order, to oldwolf-frame-dump-N.tsv next to the live file. Costs that one frame.",
    },
    Def {
        id: Id::BlackDiag,
        name: "BLACK_DIAG",
        kind: Kind::Int { default: 0, min: 0, max: 1_000_000, step: 1, trim: true, clamp: true },
        startup_only: false,
        desc: "With OLDWOLF_BLACK_DIAG=<pixel shaders>: a new number logs what the next draws of those shaders read and what they left in the G-buffer, 64 lines at most. 0 = off.",
    },
    Def {
        id: Id::TreeDiag,
        name: "TREE_DIAG",
        kind: Kind::Int { default: 0, min: 0, max: 1_000_000, step: 1, trim: true, clamp: true },
        startup_only: false,
        desc: "With OLDWOLF_TREE_DIAG=<vertex shaders>: a new number logs each draw's copies, mask bit, matrices, first positions and groups, 64 lines at most. 0 = off.",
    },
    Def {
        id: Id::PipeBreak,
        name: "PIPE_BREAK",
        kind: Kind::Int { default: 5, min: 0, max: 5, step: 1, trim: true, clamp: true },
        startup_only: false,
        desc: "When the pipeline changes inside a pass: 0 nothing, 1 a neutral pipeline draws a triangle outside the view first, 2 the same with no vertices, 3 no vertices and a neutral pipeline that keeps the state that is set, 4 the same as 1 (the old 4 hung the card and is gone), 5 like 1 and once more at the end of each pass, for the first draw of the next one. Makes the driver send its state again.",
    },
    b(Id::Core2CutFirst, "CORE2_CUT_FIRST", false,
        "Core 2: a segment that a store ends is cut there before its descriptors are looked up. Off: every store looks up the whole rest of the list again."),
    b(Id::Core2FastSlots, "CORE2_FAST_SLOTS", false,
        "Core 2: the memory of a descriptor is found with that of the ones before it, and shared memory that is only read is not tracked. Off: each one is looked up by itself."),
    b(Id::BatchIndirectGuard, "BATCH_INDIRECT_GUARD", false,
        "The sizes of indirect dispatches of one shader that follow each other are checked together, so they overlap on the card. Off: each one is checked by itself and the card drains before it."),
    b(Id::HotVram, "HOT_VRAM", false, "On: title memory the card reads again and again and nobody writes is copied into VRAM once and read there. Off: it is all read over PCIe."),
    b(Id::TitleDispatchArgs, "TITLE_DISPATCH_ARGS", false,
        "On: an indirect dispatch reads its size where the title put it, as on the console, and only the title's own waits hold it. Off: a shader checks each size first and the card drains for it."),
    b(Id::CoreTexIndex, "CORE_TEX_INDEX", false,
        "On: a texture that is made again keeps its place in the table of watched memory. Off: the whole table is walked for each one, with everybody waiting."),
    b(Id::MeshExpandBatch, "MESH_EXPAND_BATCH", false,
        "On: the draw commands of all mesh draws of a pass are made by one dispatch, one wave per draw. Off: a dispatch of 16 waves or more for each draw, also for the empty ones."),
    b(Id::MeshCountLanes, "MESH_COUNT_LANES", false,
        "On: the group counts of a pass's indirect mesh draws are checked side by side on the card. Off: one after the other, some 0.9 us for each draw."),
    b(Id::ReplayBatch, "REPLAY_BATCH", false,
        "On: tessellated ground pieces of a pass are computed together and drawn in one go. Off: each one computes, waits, draws and waits by itself, twice, and the second time is empty."),
    b(Id::RootRangeEpoch, "ROOT_RANGE_EPOCH", false,
        "On: a root address that was found stays known until the title maps something at that very address. Off: until it maps anything anywhere, some 4,000 searches per frame."),
    b(Id::NarrowBarriers, "NARROW_BARRIERS", false,
        "Record narrow Vulkan barrier scopes matching the title's resource barriers, enhanced barriers, and Sync*X flags instead of draining the whole card on every barrier."),
    b(Id::Core2ReuseCount, "CORE2_REUSE_COUNT", false,
        "Core 2: count which commands and descriptors are the same as in the frames before, and time the parts of recording. Costs some of what it measures. Off: nothing is counted."),
    b(Id::FrameUses, "FRAME_USES", false,
        "With FRAME_DUMP: also write what every job of that frame reads and writes, to oldwolf-frame-uses-N.tsv. Costs that one frame."),
    b(Id::HotVramFirst, "HOT_VRAM_FIRST", false,
        "With HOT_VRAM: textures nobody has sampled for a second or two make room before pages of title memory leave the card, and none are made ahead into the room those pages need. Off: textures fill the card until the pages have to go, and then the card reads them over PCIe."),
    Def {
        id: Id::HotVramFloor,
        name: "HOT_VRAM_FLOOR",
        kind: Kind::Int { default: 0, min: 0, max: 512, step: 32, trim: true, clamp: true },
        startup_only: false,
        desc: "With HOT_VRAM: MiB that stay free on the card. With less, 64 MiB of pages go home; they come back once there is that much, 64 and 32 more. 0 as before: 320, and 64 and 64 more. Under 256 the driver may run out: not lower than 192.",
    },
    b(Id::TailsByCount, "TAILS_BY_COUNT", false,
        "Which small mips the title wrote over is told by one count for each, and only those are looked at. Off: every texture that has them is taken and asked in every frame, 7 to 11 ms of a processor in a city."),
    b(Id::ColdList, "COLD_LIST", false,
        "The textures that may go when the card is full are looked for and sorted once in 16 frames. Off: in every frame that needs room."),
    b(Id::ImagePoolPack, "IMAGE_POOL_PACK", false,
        "When the card is full, of all textures nobody has used for 240 frames those in the emptiest block of card memory go first, so that whole blocks come free. Off: by age, and some 300 MiB stand empty inside the blocks."),
    Def {
        id: Id::IdleTexturesMib,
        name: "IDLE_TEXTURES_MIB",
        kind: Kind::Int { default: 0, min: 0, max: 4096, step: 128, trim: true, clamp: true },
        startup_only: false,
        desc: "MiB of textures nobody has used for 240 frames that may stay on the card, whether there is room or not. What is over goes, 64 MiB at a look, those in the emptiest blocks first; it is loaded again when a shader wants it. 0: all stay until the card is full.",
    },
    b(Id::ReadsHere, "READS_HERE", false,
        "Looks at the title's bytes are plain reads that may fail, and a texture copied lately is compared in every fourth frame. Off: a system call for each, some 20,000 in a frame while the title streams."),
    b(Id::HolesBySize, "HOLES_BY_SIZE", false,
        "A place in a block of card memory is looked up by its size, the smallest that fits. Off: past all holes from the start of each block, a tenth of the recorders' time while textures come and go."),
    b(Id::DetileTables, "DETILE_TABLES", false,
        "Where the rows and columns of a texture lie is worked out once for each kind of texture. Off: again for every upload, on the thread that hands work to the card."),
    b(Id::Core2SpanRows, "CORE2_SPAN_ROWS", false,
        "With CORE2_SPAN_TABLE: a stretch of memory that its table does not name at once is looked for 16 at a time. Off: one by one, up to 512."),
    b(Id::BindCounts, "BIND_COUNTS", false,
        "When the title maps memory, which sections nobody shows any more is told by a count for each. Off: all views of the region are walked, up to 100,000, by the thread that hands work to the card and with its lock held."),
    b(Id::AheadDropsFailed, "AHEAD_DROPS_FAILED", false,
        "A texture made ahead whose memory the title took away before a shader sampled it leaves the list, and its room goes to others. Off: its copy is tried again every frame, 1,700 of them in run 149, 28 ms on the submit thread."),
    b(Id::Core2ViewKeys, "CORE2_VIEW_KEYS", false,
        "Which slots still hold an image view is read from a table of its own when a list gets too long. Off: from the slots, each with its page locked."),
    Def {
        id: Id::Core2AheadAFrame,
        name: "CORE2_AHEAD_A_FRAME",
        kind: Kind::Int { default: 0, min: 0, max: 1024, step: 8, trim: true, clamp: true },
        startup_only: false,
        desc: "So many textures at most are made ahead in a frame. In a fast drive of run 150 it was 180 to 240, of which a fifth was ever sampled, and their uploads took 30 ms of the submit thread. 0: no limit.",
    },
    Def {
        id: Id::AheadRest,
        name: "AHEAD_REST",
        kind: Kind::Int { default: 0, min: 0, max: 60, step: 4, trim: true, clamp: true },
        startup_only: false,
        desc: "A texture made ahead whose memory the title writes again is uploaded once more only this many frames after its last upload; one that a shader samples gets its bytes at once, as ever. 0: in the next frame, and again in every one that the title writes it.",
    },
    b(Id::ReadsByLine, "READS_BY_LINE", false,
        "With READS_HERE: the title's memory for the card is in no cache, so looks at it fetch whole lines, and of an uploaded texture one line tells most of the time that it is not empty. Off: 16 bytes at a time, and 4 KiB of each."),
    Def {
        id: Id::TailsRest,
        name: "TAILS_REST",
        kind: Kind::Int { default: 0, min: 0, max: 60, step: 4, trim: true, clamp: true },
        startup_only: false,
        desc: "Frames for which the small picture of a texture that no shader samples is left alone after the title wrote its memory, however often it writes there again; a new descriptor or a shader ends that. 0: filled again in every frame with a write, 635 a frame in a fast drive of run 150.",
    },
    b(Id::PagesAfterUse, "PAGES_AFTER_USE", false,
        "Pages a title queue maps wait for the work that used them last, not for all submitted work: over nothing at once, unmaps later. Off: behind everything, and the driver may let the card run out of work at each."),
    b(Id::RampsFirst, "RAMPS_FIRST", false,
        "Textures of one row, up to 64 KiB: tint colours, 4 of the 7 textures a frame that shaders found black in the fast drive of run 151. They are made as soon as the title writes the descriptor, before all others and past every limit, and stay on the card for 6000 frames without use. Off: they wait in line like pictures."),
    b(Id::WatchByLength, "WATCH_BY_LENGTH", false,
        "Who writes title memory looks for the textures there among those of its own length, and no longer as far to the left as the longest texture of all reaches. Off: one reach for all, a sixth of the time of the loading threads in the fast drive of run 151."),
    b(Id::BareFirst, "BARE_FIRST", false,
        "Pictures up to 1 MiB whose smallest level is over 64 texels wide have no small copy to show while they load. They are made before other pictures, up to 8 MiB a frame. Off: they wait in line, and are black when a shader is there first."),
    Def {
        id: Id::PlainTexels,
        name: "PLAIN_TEXELS",
        kind: Kind::Bool { default_on: false },
        // A program is built once.
        startup_only: true,
        desc: "Compute programs whose texel coordinates are constants packed into halves of a register get them as plain constants. The driver takes the packed ones from the wrong register: b55b3fe446eecaae writes its colour factors to random places, and the picture turns white when they hit the table (runs 153 and 155). Off: as translated.",
    },
    Def {
        id: Id::Core2SlotLane,
        name: "CORE2_SLOT_LANE",
        kind: Kind::Int { default: 0, min: 0, max: 2, step: 1, trim: true, clamp: true },
        startup_only: false,
        desc: "Core 2, with CORE2_FAST_SLOTS: 1 constant buffer views are written straight from their words, 2 as before and compared with that (slow, differences are logged), 0 as before.",
    },
    Def {
        id: Id::Core2BufferLane,
        name: "CORE2_BUFFER_LANE",
        kind: Kind::Int { default: 0, min: 0, max: 2, step: 1, trim: true, clamp: true },
        startup_only: false,
        desc: "Core 2, with CORE2_FAST_SLOTS: 1 buffer views that shaders only read are written at once, and what each names is looked up once per frame and recorder, 2 as before and compared with that (slow, differences are logged), 0 as before.",
    },
    b(Id::MeshPrepShort, "MESH_PREP_SHORT", false,
        "Core 2: a recorder finds the memory of mesh draws in the spans of its segment and knows the meshes it has met. Off: every draw looks everything up, with the mesh runtime held for the whole pass."),
    b(Id::PollNap, "POLL_NAP", false,
        "A title thread that asks over and over whether the card is done sleeps half a millisecond between two looks, after the first 0.2 ms. Off: it spins on a core until then."),
    b(Id::Core2SlotPages, "CORE2_SLOT_PAGES", false,
        "Core 2: which slots a segment named already is kept by pages of neighbours. Off: in one hash table, asked a million times a frame."),
    b(Id::Core2SpanFirst, "CORE2_SPAN_FIRST", true,
        "Core 2, with CORE2_FAST_SLOTS: the span around an address is looked for first and gives the buffer as well. Off: the buffer is looked up, then the span around it, which is the same walk twice."),
    b(Id::Core2ViewLists, "CORE2_VIEW_LISTS", true,
        "Which slots hold an image view: a list starts over when nobody else holds the view, and stays for the next slot when it is empty. Off: it is sorted with a look at every old slot, and made anew."),
    b(Id::Core2SpanKeep, "CORE2_SPAN_KEEP", true,
        "Core 2, with CORE2_FAST_SLOTS: a recorder still knows the title memory of its last segments in the next one, and more of it. Off: every segment finds it again."),
    Def {
        id: Id::MeshCacheMib,
        name: "MESH_CACHE_MIB",
        kind: Kind::Int { default: 0, min: 0, max: 512, step: 64, trim: true, clamp: true },
        startup_only: false,
        desc: "VRAM for the index lists made from meshes, 64 to 512 MiB: when it is full the oldest go, a sixteenth at a time, looked for once a frame at most. 0 as before: 128, a quarter goes at once, and each new mesh looks for old ones as long as there is too much.",
    },
    b(Id::Core2TablesOnce, "CORE2_TABLES_ONCE", false,
        "Core 2: the new textures of a segment go into the descriptor tables together, and which textures shaders reached is looked up next to the recorders. Off: the recorders stop twice for each new texture, and for that lookup."),
    b(Id::TextureRoom, "TEXTURE_ROOM", false,
        "Textures may use the free space inside the memory blocks they already have. On: they are thrown out, or put into system memory, only when that is used up too. Off: as soon as little is left outside the blocks or there are 2.5 GiB of textures, however empty the blocks are."),
    Def {
        id: Id::Core2ImagesAhead,
        name: "CORE2_IMAGES_AHEAD",
        kind: Kind::Int { default: 0, min: 0, max: 1024, step: 128, trim: true, clamp: true },
        startup_only: false,
        desc: "Core 2: a texture that shaders find by an index gets its image when a recorder meets its descriptor, on a thread of its own, and not two or three frames after the card asked for it, when it was black until then. The number is how many MiB may be made like this and not be sampled yet, 128 to 1024. 0 as before.",
    },
    b(Id::Core2RecordFirst, "CORE2_RECORD_FIRST", false,
        "Core 2: when all processor cores are busy the recorders go before the title's own threads and the loading of data. The title is two frames ahead and waits for them anyway. Off: they share with everyone."),
    b(Id::TextureKeep, "TEXTURE_KEEP", false,
        "When the card is full, only as many textures go as are lacking for what came in lately: first those made ahead that no shader ever sampled, then the ones whose last use is the longest ago, of all there are. Off: 128 or 256 MiB at a time, from 30 frames without use on, out of whichever part of the list comes up."),
    b(Id::TextureFresh, "TEXTURE_FRESH", false,
        "A texture whose bytes the title replaced is made anew in front of the next work when the title writes its descriptor, and a slot of a large table whose descriptor the title replaced by itself is brought up to date once a shader used it. Off: a shader has to sample the old picture first, and it stays for a frame or more."),
    b(Id::Core2AheadNewest, "CORE2_AHEAD_NEWEST", false,
        "Images made ahead: the newest textures first, and when the limit is reached the oldest one nobody sampled stops counting. Off: in order, and nothing is made while the limit is full of textures nobody sampled."),
    b(Id::Core2SeenFirst, "CORE2_SEEN_FIRST", false,
        "A texture a shader has sampled without its image, or with old bytes, gets into the tables before all that are only made ahead. Off: one line for both, and what is on the screen stays black until those in front of it are through."),
    Def {
        id: Id::Core2LineItems,
        name: "CORE2_LINE_ITEMS",
        kind: Kind::Int { default: 64, min: 64, max: 4096, step: 64, trim: true, clamp: true },
        startup_only: false,
        desc: "Core 2: textures that get into the tables per 33 ms, and half a MiB of bytes for each. One takes 0.07 ms of the submit thread. 64: after a sudden new view a thousand wait, and are black for more than a second.",
    },
    b(Id::TextureTails, "TEXTURE_TAILS", false,
        "Every texture keeps its small mips, up to 64 x 64, in a place of their own from when the title writes its descriptor. While its image is not there a shader sees those, blurred, as on the console. Off: it sees black."),
    b(Id::TextureTailsOld, "TEXTURE_TAILS_OLD", false,
        "With TEXTURE_TAILS: when the title puts another picture into the memory of a texture that was not in use, the small mips of the new one are shown until its image has it too. Off: the image of before, or black if there was none."),
    b(Id::BirthsSplit, "BIRTHS_SPLIT", true,
        "The barriers of new images go 256 to a call. Off: all of a submission in one call, and the driver has room for about 3,600: runs 99, 100 and 152 crashed there."),
    b(Id::EvictAside, "CORE2_EVICT_ASIDE", false,
        "Core 2: when the card is full, the thread that makes images also throws textures out. Off: the submit thread does it in front of the next work and at each present, and the card waits: in the city of run core2-102 about 10 ms a frame, however few images there were to show."),
    b(Id::TailsFirst, "TAILS_FIRST", false,
        "With TEXTURE_TAILS, while the card is full: a texture whose small mips are there gets its image when a shader samples it, not before, and with TEXTURE_TAILS_OLD the same for one whose memory got another picture. Off: images are made and filled ahead for all, and most of those are thrown out again without a use."),
    b(Id::Core2FlushPending, "CORE2_FLUSH_PENDING", false,
        "Core 2: at a submission the descriptor tables are taken alone only when something is left to send. Off: each time, and the submit thread waits until every recorder is through with its segment (29 of its 44 ms a frame in run core2-47, order_tables)."),
    b(Id::TextureHeal, "TEXTURE_HEAL", false,
        "Core 2: a texture whose copy failed shows its small mips and is asked for again when its memory is there, the watch over its bytes is tried again too, and for 120 frames after a copy the bytes are looked at once more: what the title wrote unseen is copied again. Off: the image stays black until something else renews it."),
    b(Id::TextureWritten, "TEXTURE_WRITTEN", false,
        "Core 2: when the title loads new bytes into the memory of a texture that has an image, the image gets them in front of the next work, or its small mips are shown if it was not in use. Off: only when a shader has sampled the old picture, two or three frames later."),
    b(Id::TextureAtSegment, "TEXTURE_AT_SEGMENT", false,
        "With TEXTURE_WRITTEN: the thread that hands work to the card asks for newly loaded, mapped and written textures in front of every segment, and a copy that is not ready is tried again. Off: another thread asks every 10 ms for loaded ones alone, and what was drawn in between shows the picture of before for a frame."),
    b(Id::TextureOwnWrites, "TEXTURE_OWN_WRITES", false,
        "A texture whose pages are watched is copied again for writes to its own bytes. Off: for every write to the 64 KiB around it, 20 to 35 textures a frame while driving whose picture was right (core2-159). Takes hold of each one at its next copy."),
    b(Id::SlotsFar, "SLOTS_FAR", false,
        "Core 2: slots of large tables that shaders reach by themselves are compared with the title's before its commands are recorded, and a new texture there goes to the card in time. Off: only the first 256 slots of a table are, and behind them the texture of before is shown for two or three frames."),
    b(Id::SlotsHold, "SLOTS_HOLD", false,
        "Core 2: a texture slot shows its new image only when the card is done with the first copy into it. Until then the image that was in the slot stays, if it has the same size and format, or the small mips. Off: the slot is written at once, and a frame the card has yet to run samples an image with nothing in it, or with what lay in its memory before."),
    b(Id::MissingSoft, "MISSING_SOFT", false,
        "A colour texture (compressed sRGB, 2D) of which nothing is there yet is a dark grey that alpha tests throw away. Off: black. For descriptors made from then on."),
    b(Id::CopiesAside, "COPIES_ASIDE", false,
        "Core 2: the images and copies of textures that shaders asked for are made by a thread of their own. Needs SLOTS_HOLD. Off: the thread that hands work to the card makes them, 17 ms a frame while driving (core2-161)."),
    b(Id::TablesKept, "TABLES_KEPT", false,
        "The table of offsets that a copy of a tiled texture reads is kept, and textures of a kind share it. Off: a buffer of its own for each copy."),
    b(Id::CopiesTogether, "COPIES_TOGETHER", false,
        "Core 2: textures copied in one lot are detiled side by side and then copied side by side, with one barrier between. Off: one after another, with two barriers each at which the card runs empty."),
    b(Id::ArmAside, "ARM_ASIDE", false,
        "The pages of a copied texture go read-only on a thread of their own, and a submission waits until all are. Off: the thread that hands work to the card does it, 5 to 8 ms a frame in new areas (core2-162)."),
    b(Id::CardFed, "CARD_FED", false,
        "Core 2: when the card has nothing behind what it runs, what is ready goes at once, and before a long piece of work of the submit thread as well. Off: all that is ready is looked at first, up to 16 segments."),
    b(Id::OrderLight, "ORDER_LIGHT", false,
        "Core 2: the submit thread gives at most 24 textures an image at a time and looks for new small mips 1 ms a frame, and a slot that shows the same as before is not written again, for which all recorders had to stop. Off: all of it at once."),
    Def {
        id: Id::HangMarks,
        name: "HANG_MARKS",
        kind: Kind::Int { default: 16, min: 0, max: 65_536, step: 1, trim: true, clamp: true },
        startup_only: false,
        desc: "With OLDWOLF_DRAW_MARKERS=1: after how many draws and dispatches the card notes where it is, so that a hang names the command. 1 = each. 0 = off, and nothing is kept. 16 = as OLDWOLF_DRAW_MARKER_STEP says.",
    },
    b(Id::CopiesReady, "COPIES_READY", false,
        "The thread that makes the image of a texture also finds who watches its bytes. Off: the thread that hands work to the card does at the first copy."),
    Def {
        id: Id::UnusedWait,
        name: "UNUSED_WAIT",
        kind: Kind::Int { default: 0, min: 0, max: 2, step: 1, trim: true, clamp: true },
        startup_only: false,
        desc: "New bytes of a texture no shader has used for a while are not copied in front of everything: if a few words from all over it are the same, nothing is done until a shader samples it, else it shows its small mips until then. 2 = and what does not look the same gives its image back, as if the card were full: it is another texture by now, and gets a new one once a shader samples it. 0 = all copied at once.",
    },
    b(Id::HeardOnce, "HEARD_ONCE", false,
        "Textures the title is still loading into are looked at again when a load ends, and those left for the next frame in the next frame. Off: all of them in front of every segment."),
    Def {
        id: Id::TitleFirst,
        name: "TITLE_FIRST",
        kind: Kind::Int { default: 0, min: 0, max: 2, step: 1, trim: true, clamp: true },
        startup_only: false,
        desc: "Core 2: who gets a processor core when all are busy. The title runs its small jobs below the usual priority, so our recorders, the thread that makes images and those that load pass them. 1 = those of ours are among them, 2 = behind them. 0 = as before.",
    },
    b(Id::GreyResolves, "GREY_RESOLVES", false,
        "Rays that hit: in place of each program left out that asks what the wall is made of (OLDWOLF_GREY_RESOLVES_FILE=<file> of keys), the title's own one for walls without a material, which are grey. Off: nothing says what was hit."),
    b(Id::RaysHit, "RAYS_HIT", true,
        "With trees of our own (OLDWOLF_OWN_TREES=1): off empties the scenes, so that every ray misses, as without them."),
    Def {
        id: Id::Core2Recorders,
        name: "CORE2_RECORDERS",
        kind: Kind::Int { default: 0, min: 0, max: 6, step: 1, trim: true, clamp: true },
        startup_only: false,
        desc: "Core 2: how many threads write commands for the card at a time. 0 = what OLDWOLF_CORE2_RECORDERS said at the start, 3 without it. More of them take cores from the title's own threads.",
    },
    Def {
        id: Id::OctaDiag,
        name: "OCTA_DIAG",
        kind: Kind::Int { default: 0, min: 0, max: 1_000_000, step: 1, trim: true, clamp: true },
        startup_only: false,
        desc: "With OLDWOLF_OCTA_DIAG=1 (or <vs hashes>): a new number logs GPU-time argument words for the next 16 Octa draws and inputs/outputs for the next 8 tree cull dispatches; from 100 on also all their inputs, on disk. 0 = off.",
    },
    Def {
        id: Id::ValueDiag,
        name: "VALUE_DIAG",
        kind: Kind::Int { default: 0, min: 0, max: 1_000_000, step: 1, trim: true, clamp: true },
        startup_only: false,
        desc: "With OLDWOLF_VALUE_DIAG=<compute shaders>: a new number writes the images the next dispatches of those programs read and wrote to value-N-*.raw next to the live file. 0 = off.",
    },
    b(Id::ComputeBarrierSrc, "COMPUTE_BARRIER_SRC", false,
        "Core 2: when no draw has run, wait only for compute, indirect and transfer work. NARROW_BARRIERS takes precedence."),
    b(Id::ComputeBindReuse, "COMPUTE_BIND_REUSE", false,
        "Core 2: reuse compute pipelines and descriptor sets across dispatches and push only the changed words."),
    Def {
        id: Id::MeshOrder,
        name: "MESH_ORDER",
        kind: Kind::Int { default: 0, min: 0, max: 16_384, step: 1024, trim: true, clamp: true },
        startup_only: false,
        desc: "Core 2: the triangles of a meshlet are put into an order that needs fewer runs of the vertex shader, on the card, in index lists that have been in use for a while. The number is how many meshlets a frame, 1024 to 16384. Blended draws and those that do not write depth keep the title's order. 0: every list as the title has it.",
    },
    b(Id::HotVramBig, "HOT_VRAM_BIG", false,
        "HOT_VRAM: pools of 16 to 64 MiB that shaders read through one descriptor are followed page by page as well, and so are the regions of the title beyond the first 60."),
    Def {
        id: Id::MarksEvery,
        name: "MARKS_EVERY",
        kind: Kind::Int { default: 0, min: 0, max: 16, step: 1, trim: true, clamp: true },
        startup_only: false,
        desc: "Core 2: shaders note which textures they read only one frame in this many. In the others the list looks too short to them, so they skip the memory read and the wait before each texture read. A texture new to the picture is asked for that many frames later at most. 0 or 1: every frame.",
    },
    b(Id::HotVramTold, "HOT_VRAM_TOLD", false,
        "HOT_VRAM: the two other parts that make title pages read-only and writable again (the watch over copied bytes, the watch over a texture that goes away) say so, so that a page in VRAM goes home before the write."),
    Def {
        id: Id::HotVramOwn,
        name: "HOT_VRAM_OWN",
        kind: Kind::Int { default: 0, min: 0, max: 3, step: 1, trim: true, clamp: true },
        startup_only: false,
        desc: "HOT_VRAM: pages that the card itself writes, or could write, live in VRAM too as long as the CPU leaves them alone. The CPU has no access to them meanwhile; when it comes, the bytes are brought back first and the page stays in the title's memory for a while. The title's 32-bit heap takes part when the game was started with OLDWOLF_LOW_REGION=1. 0: off. 1: on. 2: and a page the CPU came for once stays home for a long time, its neighbours too when it walks. 3: and the CPU gets it at once over a second queue, not behind all submitted work.",
    },
    b(Id::RangeCache, "RANGE_CACHE", false,
        "A recording thread of the title remembers which resource holds an address, until one appears or goes near it. Off: some thirty locks for each raw root of a draw."),
    b(Id::TargetsRest, "TARGETS_REST", false,
        "Needs OLDWOLF_PAGEABLE=1 at the start. Render targets no command has named and no shader has sampled for half a minute are worth nothing to Windows: they leave the card first, whole, and come back when used. HOT_VRAM gets their room."),
    b(Id::PlainSlots, "PLAIN_SLOTS", false,
        "Buffer views of title memory that shaders only read, raw or structured, are all in the 12 bytes of their record, like constant buffer views. Off: an object, an owner and three locks for each, some 8,000 new ones a frame."),
    Def {
        id: Id::GroupDraws,
        name: "GROUP_DRAWS",
        kind: Kind::Int { default: 0, min: 0, max: 3, step: 1, trim: true, clamp: true },
        startup_only: false,
        desc: "Draws of a pass whose order cannot be seen stand together by program, so the card changes its draw state less often. 0: the title's order. 1: passes that only write depth (shadows). 2: opaque color too; surfaces at exactly the same depth may change which one is on top. 3: also draws with a stencil test of bits that none of them writes.",
    },
    b(Id::RangeFilter, "RANGE_FILTER", false,
        "The search for the resource behind a root address asks a table of counts first and takes the lock only of buckets that hold something."),
    b(Id::RangeLists, "RANGE_LISTS", false,
        "The search for the resource behind a root address reads a short sorted list of its MiB, kept by each thread. Off: it looks at two buckets for each size."),
    b(Id::DrawChecksOnce, "DRAW_CHECKS_ONCE", false,
        "The sizes of all indirect draws of a pass are checked behind one barrier and in front of one, so the checks overlap on the card. Off: a barrier before and behind each, and the card drains for every draw."),
    Def {
        id: Id::SideQueue,
        name: "SIDE_QUEUE",
        kind: Kind::Int { default: 0, min: 0, max: 2, step: 1, trim: true, clamp: true },
        startup_only: false,
        desc: "The work of the title's compute queues runs on a compute queue of the card, beside the draws, and each waits for the other only where the title says so. 0: all on one queue. 1: a group of submissions begins behind the side work of the ones before. 2: it does not. Has to be on at the start: the images are made for both queues then.",
    },
    b(Id::HotVramRest, "HOT_VRAM_REST", false,
        "With HOT_VRAM_OWN: a page that the processor came for is tried again after 2,048 frames at the latest. Off: its rest doubles with every touch, and one that was in VRAM rests 20,000 frames."),
    b(Id::SlotCarry, "SLOT_CARRY", false,
        "A count and nothing else: the title's descriptors get a mark in the 20 bytes behind their record, and the recorders count how many of the copies in the tables have it. Off: those bytes are left alone."),
    b(Id::Core2SlotMasks, "CORE2_SLOT_MASKS", false,
        "Core 2, with CORE2_SLOT_PAGES: which descriptors a command is the first to name is asked for a page of neighbours at once. Off: one by one, some hundred for each draw."),
    b(Id::HotVramSample, "HOT_VRAM_SAMPLE", false,
        "With HOT_VRAM: what the card reads is followed in two frames of eight. What it writes is followed always. Off: in every frame, with a map entry for each buffer view of every segment."),
    Def {
        id: Id::Core2SlotsAhead,
        name: "CORE2_SLOTS_AHEAD",
        kind: Kind::Int { default: 0, min: 0, max: 32, step: 4, trim: true, clamp: true },
        startup_only: false,
        desc: "Core 2: the memory of a descriptor is asked for this many slots before its turn, so that the recorder does not wait for it (try 8). 0: when it is its turn.",
    },
    b(Id::SettleTogether, "SETTLE_TOGETHER", false,
        "Core 2: the descriptors the title wrote since the last segment are published in one go, and not in 64 parts that each have some and lock and send for themselves. Off: part by part."),
    b(Id::Core2SpanTable, "CORE2_SPAN_TABLE", true,
        "Core 2, with CORE2_SPAN_KEEP: a recorder keeps up to 512 stretches of the title's memory in a table, and finds one by its address. Off: the last 32, looked through one after the other."),
    Def {
        id: Id::UnpackFast,
        name: "UNPACK_FAST",
        kind: Kind::Int { default: 0, min: 0, max: 3, step: 1, trim: true, clamp: true },
        startup_only: false,
        desc: "What comes from disk while the title loads the city is unpacked with AVX2 and libdeflate. The console has hardware for it. 0: one symbol at a time, as before. 2: every way, and compared. 3: as 1, and zlib by a decoder of our own that uses BMI2, which the C one is built without here.",
    },
    share(Id::LookObjects, "LOOK_OBJECTS", 400, "How far objects are drawn (needs OLDWOLF_QUALITY_MENU=1, as all LOOK_ but AMBIENT)."),
    share(Id::LookTrees, "LOOK_TREES", 400, "How far trees and props are drawn, on top of LOOK_OBJECTS."),
    level(Id::LookTreeLevel, "LOOK_TREE_LEVEL", "The title's detail level of trees and their far stand-ins."),
    share(Id::LookVehicles, "LOOK_VEHICLES", 400, "How far vehicles are drawn."),
    share(Id::LookSkyline, "LOOK_SKYLINE", 400, "How far the outline of the city is drawn."),
    share(Id::LookSmall, "LOOK_SMALL", 1000, "The size under which far objects are left out. Higher: more is left out."),
    share(Id::LookLights, "LOOK_LIGHTS", 400, "How far lamps and car lights are drawn."),
    level(Id::LookDetailLevel, "LOOK_DETAIL_LEVEL", "The title's detail level of ground, water and reflections."),
    share(Id::LookCrowd, "LOOK_CROWD", 150, "How many people there are."),
    share(Id::LookTraffic, "LOOK_TRAFFIC", 150, "How many cars drive and park."),
    Def { id: Id::LookAmbient, name: "LOOK_AMBIENT", kind: Kind::Int { default: 5, min: 0, max: 400, step: 5, trim: true, clamp: true }, startup_only: false,
        desc: "The light in shadows indoors, as a share of what the run started with." },
    Def { id: Id::LookAmbientOutside, name: "LOOK_AMBIENT_OUTSIDE", kind: Kind::Int { default: 0, min: 0, max: 100, step: 10, trim: true, clamp: true }, startup_only: false,
        desc: "How much of LOOK_AMBIENT counts outdoors, in percent. 100: the same everywhere." },
    b(Id::CsPack64, "CS_PACK64", false,
        "Pack two 32-thread compute groups into one 64-lane wave for programs in OLDWOLF_CS_PACK64_KEYS (.w64 files). Off: unchanged."),
    b(Id::HostWriteShort, "HOST_WRITE_SHORT", false,
        "A load of the title takes the list of loads in flight only to go in and out of it, and a detile only to look. Off: both hold it while they change the protection of pages, and all other loads and the order thread wait."),
    Def {
        id: Id::MapShort,
        name: "MAP_SHORT",
        kind: Kind::Int { default: 0, min: 0, max: 3, step: 1, trim: true, clamp: true },
        startup_only: false,
        desc: "The title maps pages: 1: whoever reads its memory waits only where a page goes away, and not where one comes into a hole. 2: a page that is there already is left alone. 3: both. 0: neither.",
    },
    Def {
        id: Id::WatchShared,
        name: "WATCH_SHARED",
        kind: Kind::Int { default: 0, min: 0, max: 2, step: 1, trim: true, clamp: true },
        startup_only: false,
        desc: "Textures whose pages are read-only for another texture's watch. 2: watches may have some of their pages in common, which stay read-only while any of them needs it, and the card reads the bytes in place. 1: only beside one over exactly the same pages. 0: they get none, and the processor reads the bytes for each copy.",
    },
    b(Id::WatchTakes, "WATCH_TAKES", false,
        "A texture whose bytes the processor read for the last copy left its pages read-only for the older watch, and got none of its own for that. On: it takes them over, and the card reads the bytes in place from then on. Off: the processor reads them for each copy."),
    b(Id::KeyClean, "KEY_CLEAN", false,
        "Bytes of a draw state that mean nothing (blend of targets that are not there, padding) are left out of its key, so the same state is one pipeline object and one record in graphics-psos-2.bin. Off: whatever the title left there makes a new one. For the states made from then on."),
    b(Id::Core2TablesGroup, "CORE2_TABLES_GROUP", false,
        "Core 2: the submit thread writes the slots of new textures once for each group it sends, just before it does. Off: once for each segment and each part of it, and it waits for the recorders each time."),
    Def {
        id: Id::RingMirror,
        name: "RING_MIRROR",
        kind: Kind::Int { default: 0, min: 0, max: 3, step: 1, trim: true, clamp: true },
        startup_only: false,
        desc: "Constant buffer views of the title's 32-bit heap name a copy in card memory, which the recorders write for each segment. 0: the title's memory. 1: on. 2: on, and what was copied is compared when the card is done. 3: copied and compared, but shaders read the title's memory.",
    },
    Def {
        id: Id::CopyAgain,
        name: "COPY_AGAIN",
        kind: Kind::Int { default: 0, min: 0, max: 3, step: 1, trim: true, clamp: true },
        startup_only: false,
        desc: "New bytes for a texture whose image has a picture. 0: copied. 1: copied, and the log says who asked and what changed. 2: the same, and all bytes are compared where they seem to be those of before. 3: those are not copied.",
    },
    Def {
        id: Id::CopyUnused,
        name: "COPY_UNUSED",
        kind: Kind::Int { default: 0, min: 0, max: 2, step: 1, trim: true, clamp: true },
        startup_only: false,
        desc: "1: a texture no shader has used for a while gets new bytes in its small mips alone when the title writes its descriptor or has just made it, and the rest once a shader samples it. 2: and one that has small mips gets no image before that. 0: all of it at once, unless the card is full.",
    },
    b(Id::TailsLookShort, "TAILS_LOOK_SHORT", false,
        "Whether the small mips of a texture were written over is told by their own bytes. Off: by all bytes from the start of the texture to the last of them."),
    b(Id::StagedTogether, "STAGED_TOGETHER", false,
        "Core 2: the recorders share the work on the textures the title has just made, some hundred a frame in a fast ride. Off: one of them does it, and the others wait for it."),
    b(Id::WatchAsksPages, "WATCH_ASKS_PAGES", false,
        "Who begins to watch a texture's bytes asks Windows about just their pages. Off: with a call that walks all pages of the same kind behind them, for a small texture in a large view as well."),
    b(Id::ListHolds, "LIST_HOLDS", false,
        "What the draws of a command list use, its few buffers above all, is counted once by the list. Off: by each draw for each of its roots, on lines that all title threads and recorders pull at. Counts for lists begun from then on."),
    b(Id::TitleLanes, "TITLE_LANES", false,
        "The lock that keeps title memory mapped while a draw is recorded has a line of its own for each thread. Off: one line for all of them."),
    b(Id::CsPack64Proven, "CS_PACK64_PROVEN", true,
        "The 8 compute programs of 32 threads proven equal texel for texel on the RX 580 run two groups in one 64-lane wave, without a key file. Built beside the game; until then they run as before. Off: as before. CS_PACK64 still adds the programs of OLDWOLF_CS_PACK64_KEYS."),
    b(Id::UnifiedPass, "UNIFIED_PASS", true,
        "Keep draws of the same targets in one render pass across mesh, non-mesh, and multiple indirect batches so GROUP_DRAWS sorts the whole pass and state/barriers run once. Off: split on mesh kind or batch."),
    b(Id::SlotsInPlace, "SLOTS_IN_PLACE", false,
        "What a descriptor keeps is in a cell next to those of its neighbours. Off: in maps by address, behind locks, asked for each of the hundred thousand descriptors the title writes in a frame."),
    b(Id::WatchByBlock, "WATCH_BY_BLOCK", false,
        "Textures over memory that is written or mapped are in lists by blocks of 64 KiB: one step for a page. Off: searched for in a map for each length."),
    b(Id::TargetsKept, "TARGETS_KEPT", false,
        "A list keeps the last sets of targets it drew to, and goes back to one without a lock or a count. Off: each is looked up again."),
    Def {
        id: Id::TexSwap,
        name: "TEX_SWAP",
        kind: Kind::Int { default: 0, min: 0, max: 1_000_000, step: 1, trim: true, clamp: true },
        startup_only: false,
        desc: "With OLDWOLF_SWAP_DIR=<folder>: pictures of ours in place of textures of the title, as its swaps.txt says. A new number reads the list again. 0 = off.",
    },
    b(Id::LoadsCounted, "LOADS_COUNTED", false,
        "Says how much the title loads in a frame, and how much of it it had loaded before."),
    b(Id::CopiesByPlace, "COPIES_BY_PLACE", false,
        "What the copies of title memory cover together is made once after each change, and searched by halves. Off: all copies are walked for each store of the card."),
    b(Id::TargetsWakeUsed, "TARGETS_WAKE_USED", true,
        "Wake resting render/storage targets when a command's descriptor tables reference them, not only on BINDING_USAGE readbacks (which V4 shaders omit). Off: only RTV/DSV/copy/clear and BINDING_USAGE wake targets."),
    Def {
        id: Id::CsPack64Auto,
        name: "CS_PACK64_AUTO",
        kind: Kind::Int { default: 1, min: 0, max: 2, step: 1, trim: true, clamp: true },
        startup_only: false,
        desc: "Automatically pack eligible 32-thread compute programs into 64-lane RX 580 waves on a single background worker (direct gx>=2 and indirect). 0: off. 1: Tier 1 safe (no LDS, no barriers, pure SIMD or BroadcastFirst only). 2: all rewrite-eligible including HalfWave subgroup ops and LDS doubling.",
    },
    b(Id::ElideRedundantSync, "ELIDE_REDUNDANT_SYNC", true,
        "Elide redundant full barriers when no GPU command ran since the previous full barrier (including segment-start barriers) and pure read-to-read D3D12 transitions (no layout change in GENERAL). Off: emit every barrier."),
    b(Id::ClearBatch, "CLEAR_BATCH", true,
        "Batch consecutive same-extent color clears of distinct targets into one barrier and one dynamic render pass (up to 8 targets). Off: one render pass per clear."),
    b(Id::SegmentEndLight, "SEGMENT_END_LIGHT", true,
        "Skip redundant segment-end ALL_COMMANDS->HOST_READ L2 writeback when a segment has no host-visible writes (and narrow to TRANSFER_WRITE->HOST_READ after store-ending segments whose before_store already flushed), plus TOP_OF_PIPE segment start timestamp. Off: full HOST_READ barrier and ALL_COMMANDS start timestamp on every segment."),
    Def {
        id: Id::HotInHoles,
        name: "HOT_IN_HOLES",
        kind: Kind::Int { default: 0, min: 0, max: 4096, step: 128, trim: true, clamp: true },
        startup_only: false,
        desc: "With HOT_VRAM: MiB that stay free for textures inside their own blocks of card memory; what is free there beyond that holds pages of title memory the card reads. With less than half of it left, pages go home. 0: such pages only get blocks of their own, and 700 to 1,300 MiB stand empty between the textures.",
    },
    b(Id::BindJoined, "BIND_JOINED", false,
        "With CORE_MEMORY: a page run is bound together with the pieces on either side that go on in the same memory, and moved pages side by side get places side by side. Windows walks a list of all pieces of a region at every bind (5 to 7 ms a frame in parts of a city drive); this keeps the list short. Off: every run stays a piece of its own."),
    Def {
        id: Id::HotBlocks,
        name: "HOT_BLOCKS",
        kind: Kind::Int { default: 16, min: 16, max: 48, step: 4, trim: true, clamp: true },
        startup_only: false,
        desc: "With HOT_VRAM: how many blocks of 64 MiB of their own the pages the card reads may take while card memory is free. 16: 1 GiB.",
    },
    b(Id::PagesByReader, "PAGES_BY_READER", false,
        "With PAGES_AFTER_USE: a page the title maps other memory over waits for submitted work only when some of it can read the page: a shader that was given an address in front of it in the same region, or a copy of a texture that is still under way. Pages in the heaps of streamed textures mostly have neither. Off: such a bind waits for everything submitted, and the card runs dry behind it (7 to 9 ms each)."),
    b(Id::BindClock, "BIND_CLOCK", false,
        "A thread waits for every sparse bind and notes how long the card's side of it took (log line 'oldwolf bind waits'). For measuring only."),
    Def {
        id: Id::HotOwnEvery,
        name: "HOT_OWN_EVERY",
        kind: Kind::Int { default: 4, min: 1, max: 600, step: 4, trim: true, clamp: true },
        startup_only: false,
        desc: "With HOT_VRAM_OWN: frames between two exchanges that take pages of the card's own into card memory. The binds of each wait for everything submitted, and the card runs dry behind them. More frames: fewer and larger exchanges, and a page stays in system memory a little longer.",
    },
    Def {
        id: Id::HotOwnGroup,
        name: "HOT_OWN_GROUP",
        kind: Kind::Int { default: 64, min: 0, max: 384, step: 32, trim: true, clamp: true },
        startup_only: false,
        desc: "With HOT_VRAM_OWN: pages of the card's own go into card memory together, so many at once, or when one has waited 144 frames. Each group holds the card, small or large. 0: as soon as one is ready.",
    },
    b(Id::ReleasedKept, "RELEASED_KEPT", false,
        "With PAGES_AFTER_USE: a page the title takes away stays bound after its last use, until something is mapped at its address or its memory gets another one; then it goes with that bind. Most bound pieces of a drive only take pages away, and Windows walks a long list for each. Off: it goes with the first bind after its last use."),
    Def {
        id: Id::LoadsBehind,
        name: "LOADS_BEHIND",
        kind: Kind::Int { default: 0, min: 0, max: 2, step: 1, trim: true, clamp: true },
        startup_only: false,
        desc: "TITLE_FIRST for the threads alone that unpack what the title loads: 1 = with the title's small jobs, 2 = behind them. The usual priority is above those jobs, which the frame waits for: in a city drive they are ready and get no core while loads take one of the six. More: loads can come later. 0 = as TITLE_FIRST says.",
    },
    b(Id::ReleasedBeside, "RELEASED_BESIDE", false,
        "With PAGES_AFTER_USE and CORE_NULL_PAGES: pages the title took away are unbound on a second queue of the card, and no submit waits for it. Every submit waits for the last bind of the main queue, some 1 to 2.5 ms for each and 0.03 ms for each piece, and in a city drive about half of the pieces are such pages. Off: they go with the other binds."),
    b(Id::LongFrames, "LONG_FRAMES", false,
        "One line in the log for each frame that takes more than 1.5 times the mean of about 30 before it: its time, that of the card, and what the page binds did in it (with BIND_CLOCK how long the longest took and what they stood for). At most 3000 lines a run."),
    b(Id::NewPagesBeside, "NEW_PAGES_BESIDE", false,
        "With CORE_NULL_PAGES, with or without CORE_ZERO_PAGES: a page that gets memory where no work can read anything yet is bound on a second queue of the card. A bind of the main queue stands behind all work before it, so the card runs dry at each one and then waits for it, 1 to 2.5 ms and 0.03 ms for each piece. Beside, it is made while the card still works, and only what comes after waits for it. Never on before its card test has passed (`gpu_binds_beside_under_load`). Off: they go with the other binds."),
    b(Id::HotRestGrows, "HOT_REST_GROWS", false,
        "With HOT_VRAM_REST: a page the processor fetched out of video memory rests twice as long each time it does so again, 2,048 to 20,000 frames. Each way in or out is a bind the card runs dry at. Off: it is taken again after 2,048 frames, however often that went wrong."),
    b(Id::HotBesideTextures, "HOT_BESIDE_TEXTURES", false,
        "With HOT_VRAM, HOT_VRAM_TOLD and WATCH_SHARED=2: a page in which a watched texture lies may be held in VRAM as well. A model keeps its textures and its geometry side by side, so the geometry of cars was read over PCIe, some 2,400 pages in a city. What a texture's watch has read-only stays so, and before it closes or opens pages the one in VRAM goes home. Off: such pages stay in system memory."),
    b(Id::FogStepsTogether, "FOG_STEPS_TOGETHER", false,
        "The title shades fog and lit air in 36 dispatches by class of tile, one behind the other without a barrier, each with its size from the card. On: all those sizes are checked at once in front, and the 36 overlap as on the console. Off: each is checked by itself and the card drains before it, four times some 2 ms for a few waves."),
    Def {
        id: Id::SwapchainImages,
        name: "SWAPCHAIN_IMAGES",
        kind: Kind::Int { default: 0, min: 0, max: 4, step: 1, trim: true, clamp: true },
        startup_only: false,
        desc: "How many pictures the window has to show. With two, one is on the screen and the next can only be drawn when the one before it is shown: in a window the driver then holds the thread that hands work to the card, for up to a frame, wherever it is. Two frames at most are on their way in any case. 0: as few as the surface asks for and one more, two on this card. A change makes the pictures anew, as a change of the window's size does.",
    },
    b(Id::ReadPagesBeside, "READ_PAGES_BESIDE", false,
        "With NEW_PAGES_BESIDE: a page that gets other memory while work on the card can still read it as it is goes beside too. The thread that hands work to the card waits until that work is done and binds then. On the main queue such a bind stands behind all work, the card runs dry, and the driver takes its time before it lets the next work go. Never on before its card test has passed (`gpu_binds_beside_under_load`). Off: they go with the binds of the main queue."),
    b(Id::DepthScratch, "DEPTH_SCRATCH", false,
        "Core 2 reuses one 8 MiB device-local buffer on the graphics queue for depth UAV copies. It stays allocated after switching off. Larger planes keep the usual staging path."),
    b(Id::DepthScratchTrace, "DEPTH_SCRATCH_TRACE", false,
        "In a Core 2 frame dump, log depth plane staging and time preparation and dispatch separately. The named compute row then measures the final copy."),
    b(Id::CompactGuards, "COMPACT_GUARDS", false,
        "Core 2 allocates indirect guard buffers only when used and grows them by demand. Their own small blocks get high priority with PAGEABLE. Off reserves 5 MiB per command slot."),
    b(Id::VramLedger, "VRAM_LEDGER", false,
        "Report device allocation categories, unused buffer space and command slot staging with the periodic Core 2 memory figures."),
    Def {
        id: Id::RayDiag,
        name: "RAY_DIAG",
        kind: Kind::Int { default: 0, min: 0, max: 9999, step: 1, trim: true, clamp: true },
        startup_only: false,
        desc: "A new number captures one ray frame. 1 reads the original buffers. 2 adds hit counters. 3 and up also trace V4 node visits and replay sampled rays on the CPU. Capture may pause the frame. 0 disables capture.",
    },
    b(Id::GpuWritesKeepOwn, "GPU_WRITES_KEEP_OWN", false,
        "Core 2 marks GPU memory and title writes with card cause so HOT_VRAM_OWN pages stay in VRAM instead of stalling the order thread in host bring-back."),
    b(Id::OrderLockShort, "ORDER_LOCK_SHORT", false,
        "Hold the title memory read lock only per texture upload and tail fill, and chunk cold texture eviction under the views lock."),
    Def {
        id: Id::OpusPriority,
        name: "OPUS_PRIORITY",
        kind: Kind::Int { default: 0, min: 0, max: 3, step: 1, trim: true, clamp: true },
        startup_only: false,
        desc: "Priority of the Opus audio decoder thread: 0 = time-critical (legacy), 1 = highest, 2 = above normal, 3 = normal.",
    },
    b(Id::BesideReleaseBatch, "BESIDE_RELEASE_BATCH", false,
        "With RELEASED_BESIDE: coalesce small batches of released-page unbinds until 48 entries accumulate or 50 ms elapse, reducing sparse-bind driver overhead on the order thread."),
    b(Id::FastCoreWatch, "FAST_CORE_WATCH", false,
        "Avoid redundant core_source watch probes on texture uploads and skip re-indexing physical watch spans when the title mapping epoch has not changed."),
    b(Id::PrioritySafe, "PRIORITY_SAFE", false,
        "Keep the background image thread at normal priority and cap DirectStorage workers at below-normal to prevent lock priority inversion and streaming starvation."),
    b(Id::AheadFirst, "AHEAD_FIRST", false,
        "Serve already-sampled screen textures before creating blurry placeholder tails and alternate tails with ahead full-res textures so roads stay sharp during fast drives."),
    b(Id::UnreadPagesBeside, "UNREAD_PAGES_BESIDE", false,
        "With NEW_PAGES_BESIDE and PAGES_AFTER_USE: a page that gets other memory goes beside at once, whatever still runs, when nobody on the card reads it: a texture of the title lies there and no buffer, the card was never given an address in it, and no copy of a texture has it. Shaders sample our images, not those pages. On the main queue such a bind stands behind all work and the card runs dry. Never on before its card test has passed (`gpu_binds_beside_under_load`). The log line 'oldwolf unread pages' counts with it off too."),
    Def {
        id: Id::LoadReaders,
        name: "LOAD_READERS",
        kind: Kind::Int { default: 0, min: 0, max: 32, step: 1, trim: true, clamp: true },
        startup_only: false,
        desc: "How many of the threads that load what the title asks for work at once. There are as many as VICTORY_DSTORAGE_WORKERS says at the start (without it, one for each processor core), so more than that changes nothing. To compare 6 and 12 in one drive: start with 12. 0: all of them, as before.",
    },
    b(Id::FastDispatchPrep, "FAST_DISPATCH_PREP", false,
        "Use a direct stack lookup table for compute table_uses, skip sorting already-ordered read lists, and omit no-op RecordedNative entries from segment vectors while preserving usage tracking."),
    b(Id::CopyStagingSlice, "COPY_STAGING_SLICE", false,
        "Sub-allocate mapped staging slices from pooled 4 MiB buffers for old-path texture uploads instead of creating a new VkBuffer per upload."),
    b(Id::TailWatchOnce, "TAIL_WATCH_ONCE", false,
        "Reuse the full-range readability scan in make_tail to register the ear listener and tail counter without repeating VirtualQuery or hot::written."),
    b(Id::BindlessSendCoalesce, "BINDLESS_SEND_COALESCE", false,
        "Coalesce contiguous buffer, image, and texel descriptor writes in Bindless::send into multi-element vkUpdateDescriptorSets runs using reusable scratch storage."),
    b(Id::SyncLaneFastFresh, "SYNC_LANE_FAST_FRESH", false,
        "Short-circuit unchanged slots at the top of sync_by_lane without dropping the held native SlotPage lock or double-reading slot words, and hoist root cache epoch loads per draw stage."),
    b(Id::UnreadPagesLifetime, "UNREAD_PAGES_LIFETIME", false,
        "Expire per-page address stamps in UNREAD_PAGES_BESIDE once the GPU work value and a 2-frame recorder safety margin have completed, stamping removed live buffers on destruction. Works with UNREAD_PAGES_BESIDE=0 to dry-count recoverable main binds."),
    b(Id::GroupPageStamps, "GROUP_PAGE_STAMPS", true,
        "Share one lifetime stamp across each complete group of 16 pages in a read. Edges keep individual stamps. Off updates every page separately and still honours all earlier marks."),
    b(Id::ViewCursor, "VIEW_CURSOR", true,
        "Find the first mapped view once, then continue from the same position in the snapshot. Off searches again for the range to walk."),
    b(Id::UnmapsLater, "UNMAPS_LATER", true,
        "Pages the title takes away outside the order of a queue go a few frames later on the queue beside, as the ordered ones do. A bind of the main queue for them alone holds the card until all work before it is done. Needs RELEASED_BESIDE."),
    Def {
        id: Id::LoadsKept,
        name: "LOADS_KEPT",
        kind: Kind::Int { default: 0, min: 0, max: 8192, step: 256, trim: true, clamp: true },
        startup_only: false,
        desc: "MiB of what the title loaded that stay unpacked in memory, at most: it leaves room for other allocations (see LOADS_ADAPTIVE_RESERVE), and gives back when others need it. It throws loads away and asks for them again: standing still in the city that was nine of ten in run 1788. One that is still here is copied, not read and unpacked. Only packed loads from files, and from the second time on. What saves the least time for its memory goes first. The log line 'oldwolf loads kept' says how many were here, how much work that spared and the limit now. 0: nothing is kept, as before.",
    },
    b(Id::LoadsAdaptiveReserve, "LOADS_ADAPTIVE_RESERVE", true,
        "On PCs with at least 24 GiB, grow LOADS_KEPT gradually, aiming to leave 2304 MiB of physical and commit headroom. Release the cache below 2048 MiB. Off or on smaller PCs, keep the original 3 GiB reserve."),
    b(Id::TinyCapture, "TINY_CAPTURE", false,
        "Capture one large indexed 0a2ea81c / 19acd330 draw for the offline triangle test. May pause rendering. Disarms on completion or failure."),
    b(Id::BindJoinZeros, "BIND_JOIN_ZEROS", false,
        "With CORE_ZERO_PAGES and BIND_JOINED: merge adjacent empty sparse-buffer pieces up to the 16 MiB shared zero block and join contiguous same-section beside_new binds so unmapped and new runs collapse into fewer VAD entries."),
    Def {
        id: Id::BesideMainOffload,
        name: "BESIDE_MAIN_OFFLOAD",
        kind: Kind::Int { default: 0, min: 0, max: 1, step: 1, trim: true, clamp: true },
        startup_only: false,
        desc: "With NEW_PAGES_BESIDE: move safe main-queue sparse binds to the beside queue. 0: off (dry-count only). 1: move read-only hot-VRAM card_owns host binds beside (beside::send_new calls hot::applied and hot cooling waits for beside). Unordered read_before offload is kept off until per-page reader counters prove no real reader is active.",
    },
    b(Id::TargetsWakeAttachments, "TARGETS_WAKE_ATTACHMENTS", false,
        "Update GuestImageState.named and wake resting RTV/DSV attachments on cached AttachmentSlot::resolve and Clear/ClearDepth/NativeDraw commands so active targets never get evicted by TARGETS_REST."),
    b(Id::SyncElideDisjoint, "SYNC_ELIDE_DISJOINT", false,
        "Track intra-segment image and guest-buffer reads/writes in core2 recording and elide PipelineSync barriers that are trailing at segment end, clean since last full barrier, or strictly disjoint (no RAW/WAW/WAR conflict) from upcoming commands."),
    b(Id::GpuShaderCleanup, "GPU_SHADER_CLEANUP", false,
        "Run bit-exact SPIR-V cleanup (non-escaping scalar Function mem2reg, dominator CSE for UnpackHalf2x16/AccessChain/UniformConstant loads, DCE) on compute and graphics pipelines plus direct_marks::apply_dedup fallback when vertex_usage::apply_v2 returns None."),
    b(Id::LoadsOnDisk, "LOADS_ON_DISK", true,
        "What the title loaded is kept on disk as it was unpacked, and read from there the next time, also in later runs. Only with OLDWOLF_UNPACKED_GB=<room> at the start (and OLDWOLF_UNPACKED_DIR). The log line 'oldwolf loads on disk per frame' says how many came from there. 0: read and unpacked every time, as before."),
    b(Id::GameFirst, "GAME_FIRST", false,
        "Windows runs the game before other programs of normal priority (priority class above normal) when all cores are busy. The order among the game's own threads stays. 0: the class it was started with."),
    b(Id::ListSpares, "LIST_SPARES", false,
        "The room for a command list's commands goes round: a list that is reset while the card still has its last commands takes the room of one that is done, and does not grow a new one from nothing. The log line 'oldwolf list spares' counts them. 0: a new one, as before."),
    b(Id::GpuShaderOpt, "GPU_SHADER_OPT", false,
        "Enable RX 580 card-proven bit-exact shader occupancy winners (live-switchable, default off). First piece: 13-fetch 7dc3d9d5da33c639 pack64 (+5.27% on RX 580, 0 byte diffs)."),
    Def { id: Id::RenderScale, name: "RENDER_SCALE", kind: Kind::Int { default: 0, min: 0, max: 100, step: 25, trim: true, clamp: true }, startup_only: false,
        desc: "At how many percent of the output's width and height the title draws, 20 to 100 (needs OLDWOLF_QUALITY_MENU=1). A change has the title make its targets again. Over 66 only with VICTORY_RENDER_ROOM=1 at the start, else the console's. 0: the console's (2/3)." },
    b(Id::Core2PacedRecord, "CORE2_PACED_RECORD", false,
        "Share long draw runs between recorders. Send a short first part when the GPU is empty. While two submission groups are outstanding, leave more CPU time for the title."),
    Def {
        id: Id::Core2LightSlots,
        name: "CORE2_LIGHT_SLOTS",
        kind: Kind::Int { default: 0, min: 0, max: 2, step: 1, trim: true, clamp: true },
        startup_only: false,
        desc: "Core 2, with CORE2_FAST_SLOTS: of a buffer view that shaders only read, in a region of the title's memory, a recorder keeps the title's record and the card's address and nothing else. 2: every such slot is read back and compared.",
    },
    Def { id: Id::FrameGen, name: "FRAME_GEN", kind: Kind::Int { default: 0, min: 0, max: 2, step: 2, trim: true, clamp: true }, startup_only: false,
        desc: "2: one made picture is shown between each two of the title's, on a second graphics card if there is one, else on the title's. The present copies each finished picture into memory and waits for nothing. The log line 'oldwolf frame gen' says how many a second. 0: off, no window, thread or copy." },
    Def { id: Id::Upscaler, name: "UPSCALER", kind: Kind::Int { default: 0, min: 0, max: 1, step: 1, trim: true, clamp: true }, startup_only: false,
        desc: "What scales the drawn picture up (needs OLDWOLF_QUALITY_MENU=1 and OLDWOLF_CORE2=1). 1: FSR 3.1; the title changes to its FidelityFX path and makes its targets again, with the same render scale. 0: the title's own." },
    b(Id::ShaderNotice, "SHADER_NOTICE", true,
        "A line at the top of the picture while a shader is translated or a pipeline built, even a single one, and a moment after. What comes from the cache does not count."),
    b(Id::Core2DeferDraws, "CORE2_DEFER_DRAWS", false,
        "Core 2: capture thin draw and mesh state on the title's command-list threads without per-draw Box<NativeDraw>, and prepare + discover draws in one fused pass on the recorders. 0: prepare NativeDraw on the title's threads, as before."),
    Def { id: Id::NativeDraws, name: "NATIVE_DRAWS", kind: Kind::Int { default: 0, min: 0, max: 2, step: 1, trim: true, clamp: true }, startup_only: true,
        desc: "1 records engine draws directly when only inline roots changed or all bindings are current. 2 compares both paths and submits the original. Requires CORE2_DEFER_DRAWS. Restart to change." },
    Def { id: Id::AmbientMemory, name: "AMBIENT_MEMORY", kind: Kind::Int { default: 0, min: 0, max: 100, step: 25, trim: true, clamp: true }, startup_only: false,
        desc: "The light we add in shadows also comes from where the camera looked before, by direction in the world, with this share in percent. 0: only from what is in the picture, so it changes as the camera turns." },
    Def { id: Id::LongestStep, name: "LONGEST_STEP", kind: Kind::Int { default: 0, min: 0, max: 1000, step: 25, trim: true, clamp: true }, startup_only: false,
        desc: "The longest time in ms the title's clock moves on in one frame. A frame that stood still longer is not one huge step for its physics (boats sank); the game is late by what is over. 0: the PC's own clock." },
    Def { id: Id::MenuLanguage, name: "MENU_LANGUAGE", kind: Kind::Int { default: 0, min: 0, max: 2, step: 1, trim: true, clamp: true }, startup_only: false,
        desc: "The language of the menu. 0: as Windows, 1: Turkish, 2: English." },
    Def { id: Id::SkyRaysStop, name: "SKY_RAYS_STOP", kind: Kind::Int { default: 0, min: 0, max: 100, step: 25, trim: true, clamp: true }, startup_only: false,
        desc: "The title's light rays from points on the screen are followed through the depth picture, and what stands in their way keeps out this share of the sky's light, in percent: the inside of trees, under cars and roofs. 0: every ray gets the whole sky, as without raytracing." },
    Def { id: Id::MissedReflections, name: "MISSED_REFLECTIONS", kind: Kind::Int { default: 0, min: 0, max: 100, step: 25, trim: true, clamp: true }, startup_only: false,
        desc: "Reflected rays that the title's way over the screen lost are followed farther, and a bit over the picture's edges: this share of them, in percent. 0: every one gets the sky, as without raytracing." },
    b(Id::RoomReflections, "ROOM_REFLECTIONS", true,
        "Indoors, a reflected ray that found nothing gets the light of the room in place of the sky: floors and counters in shops do not shine white."),
    b(Id::SmallAtOnce, "SMALL_AT_ONCE", true,
        "Small pictures the title's processor draws are copied as soon as they change, also after some frames without use: what is hidden is judged by the newest one."),
    Def { id: Id::SparksRoom, name: "SPARKS_ROOM", kind: Kind::Int { default: 150, min: 0, max: 10000, step: 50, trim: true, clamp: true }, startup_only: false,
        desc: "Dust and other small things in the air of a room get at most this much of the room's own light, in percent. Without raytracing they have the light of the open sky, and stand out as white dots. 0: as the title lights them." },
    Def { id: Id::SparksOpen, name: "SPARKS_OPEN", kind: Kind::Int { default: 1200, min: 0, max: 10000, step: 100, trim: true, clamp: true }, startup_only: false,
        desc: "The same out of doors: at most this much of the picture's mean light, in percent (red streaks of dust near lamps at night). 0: as the title lights them." },
    b(Id::LoadingScreen, "LOADING_SCREEN", true,
        "A picture with the progress in place of the black window, from the start until the title draws something itself. Once per start."),
    Def { id: Id::WhiteBalance, name: "WHITE_BALANCE", kind: Kind::Int { default: 1, min: 0, max: 1, step: 1, trim: true, clamp: true }, startup_only: false,
        desc: "1: the title turns its picture back towards white light as its time cycle says for the place and the hour. 0: it does not, for a picture that is too yellow or too blue because the light measured around the camera is wrong. The log line 'oldwolf white balance' has the title's numbers." },
    b(Id::MemoryByRoom, "AMBIENT_MEMORY_BY_ROOM", true,
        "What AMBIENT_MEMORY has seen out of doors does not count in a room, nor the other way round. Off: a dark room is taken for as bright as the street before it until the camera has looked everywhere, and dust and floors in it may be that bright."),
];

pub(crate) const fn def(id: Id) -> &'static Def {
    &DEFS[id as usize]
}

const fn default_of(kind: Kind) -> i64 {
    match kind {
        Kind::Bool { default_on } => default_on as i64,
        Kind::Int { default, .. } => default,
    }
}

pub(crate) const fn default_value(id: Id) -> i64 {
    default_of(DEFS[id as usize].kind)
}

static VALUES: [AtomicI64; COUNT] = {
    let mut values = [const { AtomicI64::new(0) }; COUNT];
    let mut i = 0;
    while i < COUNT {
        values[i] = AtomicI64::new(default_of(DEFS[i].kind));
        i += 1;
    }
    values
};

/// Where a switch's current value came from.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(crate) enum Source {
    Code = 0,
    Env = 1,
    File = 2,
    Menu = 3,
    Ab = 4,
}

impl Source {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Source::Code => "code",
            Source::Env => "env",
            Source::File => "file",
            Source::Menu => "menu",
            Source::Ab => "a/b",
        }
    }
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Source::Env,
            2 => Source::File,
            3 => Source::Menu,
            4 => Source::Ab,
            _ => Source::Code,
        }
    }
}

static SOURCES: [AtomicU8; COUNT] = [const { AtomicU8::new(0) }; COUNT];

/// Hot path: one relaxed load.
#[inline]
pub(crate) fn on(id: Id) -> bool {
    VALUES[id as usize].load(Relaxed) != 0
}

/// Hot path: one relaxed load.
#[inline]
pub(crate) fn int(id: Id) -> i64 {
    VALUES[id as usize].load(Relaxed)
}

pub(crate) fn source(id: Id) -> Source {
    Source::from_u8(SOURCES[id as usize].load(Relaxed))
}

pub(crate) fn is_default(id: Id) -> bool {
    int(id) == default_value(id)
}

/// The value the old `OnceLock` reader produced for this env value.
pub(crate) fn parse_env(kind: Kind, value: Option<&str>) -> i64 {
    match kind {
        Kind::Bool { default_on } => match value {
            None => default_on as i64,
            Some(v) if default_on => (v != "0") as i64,
            Some(v) => (v == "1") as i64,
        },
        Kind::Int { default, min, max, trim, clamp, .. } => {
            let parsed = value
                .and_then(|v| if trim { v.trim() } else { v }.parse::<u64>().ok())
                .and_then(|n| i64::try_from(n).ok())
                .unwrap_or(default);
            if clamp { parsed.clamp(min, max) } else { parsed }
        }
    }
}

/// A value typed in the live file or a preset: `1/0`, `on/off`,
/// `true/false`, or a whole number for an int switch.
pub(crate) fn parse_value(kind: Kind, text: &str) -> Option<i64> {
    let t = text.trim();
    match kind {
        Kind::Bool { .. } => match t.to_ascii_lowercase().as_str() {
            "1" | "on" | "true" | "yes" => Some(1),
            "0" | "off" | "false" | "no" => Some(0),
            _ => None,
        },
        Kind::Int { min, max, .. } => t.parse::<i64>().ok().filter(|n| *n >= min).map(|n| n.min(max)),
    }
}

pub(crate) fn find(name: &str) -> Option<Id> {
    let name = name.trim();
    let name = name.strip_prefix("OLDWOLF_").unwrap_or(name);
    DEFS.iter().find(|d| d.name.eq_ignore_ascii_case(name)).map(|d| d.id)
}

/// `NAME=value` lines; `#` comments; unknown names and bad values are
/// returned as errors for the log, the rest as changes.
pub(crate) fn parse_file(text: &str) -> (Vec<(Id, i64)>, Vec<String>) {
    let mut changes = Vec::new();
    let mut errors = Vec::new();
    for line in text.lines() {
        let line = line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let Some((name, value)) = line.split_once('=') else {
            errors.push(format!("no '=' in '{line}'"));
            continue;
        };
        let Some(id) = find(name) else {
            errors.push(format!("unknown switch '{}'", name.trim()));
            continue;
        };
        match parse_value(def(id).kind, value) {
            Some(v) => changes.push((id, v)),
            None => errors.push(format!("bad value '{}' for {}", value.trim(), def(id).name)),
        }
    }
    (changes, errors)
}

/// The live file text for the given values, one line per switch.
pub(crate) fn format_file(values: &[i64; COUNT]) -> String {
    let mut out = String::from(
        "# Gold Wolf live switches. Edit and save: applied at the next frame.\n# NAME=value; the menu (Num 0 / F1) writes this file too.\n",
    );
    for d in &DEFS {
        let _ = writeln!(out, "{}={}", d.name, values[d.id as usize]);
    }
    out
}

pub(crate) fn snapshot() -> [i64; COUNT] {
    std::array::from_fn(|i| VALUES[i].load(Relaxed))
}

// ---------------------------------------------------------------------------
// Changes, frame boundary, trail

struct Pending {
    id: Id,
    value: i64,
    source: Source,
}

static PENDING: Mutex<Vec<Pending>> = Mutex::new(Vec::new());
static HAS_PENDING: AtomicBool = AtomicBool::new(false);
static FRAME: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Refused {
    StartupOnly,
}

/// Queue a change for the next frame boundary.
pub(crate) fn request(id: Id, value: i64, source: Source) -> Result<(), Refused> {
    if def(id).startup_only {
        println!(
            "oldwolf live switch refused | name={} value={value} source={} reason=restart",
            def(id).name,
            source.label()
        );
        return Err(Refused::StartupOnly);
    }
    if source == Source::Menu {
        remember(id);
    }
    let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    pending.retain(|p| p.id != id);
    pending.push(Pending { id, value, source });
    HAS_PENDING.store(true, Relaxed);
    Ok(())
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct TrailEntry {
    pub(crate) id: Id,
    pub(crate) value: i64,
    pub(crate) frame: u64,
    pub(crate) unix_ms: u64,
    pub(crate) source: Source,
}

const TRAIL_LEN: usize = 16;
static TRAIL: Mutex<VecDeque<TrailEntry>> = Mutex::new(VecDeque::new());

fn unix_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64)
}

fn push_trail(entry: TrailEntry) {
    let mut trail = TRAIL.lock().unwrap_or_else(|e| e.into_inner());
    if trail.len() == TRAIL_LEN {
        trail.pop_front();
    }
    trail.push_back(entry);
}

/// The last switch changes, newest last, for fault/TDR/exit reports.
pub(crate) fn trail_text() -> String {
    let trail = TRAIL.lock().unwrap_or_else(|e| e.into_inner());
    let mut out = String::new();
    let _ = writeln!(out, "live switch trail ({} changes, newest last):", trail.len());
    for e in trail.iter() {
        let _ = writeln!(
            out,
            "  {} = {} frame={} unix_ms={} source={}",
            def(e.id).name,
            e.value,
            e.frame,
            e.unix_ms,
            e.source.label()
        );
    }
    let _ = writeln!(out, "  non-default now: {}", non_default_text());
    out
}

/// Writes the trail into a device-lost / fault / exit report.
pub(crate) fn write_trail(out: &mut dyn std::io::Write) {
    let _ = out.write_all(trail_text().as_bytes());
}

pub(crate) fn trail() -> Vec<TrailEntry> {
    TRAIL.lock().unwrap_or_else(|e| e.into_inner()).iter().copied().collect()
}

pub(crate) fn non_default_text() -> String {
    let mut out = String::new();
    for d in &DEFS {
        let v = int(d.id);
        if v != default_value(d.id) {
            if !out.is_empty() {
                out.push(',');
            }
            let _ = write!(out, "{}={v}", d.name);
        }
    }
    if out.is_empty() {
        out.push_str("none");
    }
    out
}

static GENERATION: AtomicU64 = AtomicU64::new(0);

/// Bumped whenever a value changes; the menu redraws on change.
pub(crate) fn generation() -> u64 {
    GENERATION.load(Relaxed)
}

pub(crate) fn frame() -> u64 {
    FRAME.load(Relaxed)
}

/// Called once per presented frame, before the next frame records. Applies
/// queued changes (one snapshot per frame) and drives an A/B run.
pub(crate) fn frame_boundary() {
    let frame = FRAME.fetch_add(1, Relaxed) + 1;
    if AB_ACTIVE.load(Relaxed) {
        ab_tick(Instant::now());
    }
    if HAS_PENDING.swap(false, Relaxed) {
        apply_pending(frame);
    }
}

fn dstorage_behind_level(title_first: i64, loads_behind: i64, priority_safe: bool) -> u8 {
    let cap = if priority_safe { 1 } else { 2 };
    title_first.max(loads_behind).clamp(0, cap) as u8
}

/// Values that code below this crate reads.
fn tell() {
    victory_hle::modules::dstorage::UNPACK_FAST.store(int(Id::UnpackFast) as u8, Relaxed);
    victory_hle::modules::loads::ON.store(on(Id::LoadsCounted), Relaxed);
    #[cfg(windows)]
    victory_hle::modules::kept_disk::ON.store(on(Id::LoadsOnDisk), Relaxed);
    victory_hle::modules::kept::ADAPTIVE_RESERVE.store(on(Id::LoadsAdaptiveReserve), Relaxed);
    victory_hle::modules::kept::MIB.store(int(Id::LoadsKept).clamp(0, i64::from(victory_hle::modules::kept::MOST_MIB)) as u32, Relaxed);
    victory_hle::modules::dstorage::READERS_AT_ONCE.store(int(Id::LoadReaders).clamp(0, 32) as u8, Relaxed);
    victory_hle::modules::xmem::MAP_SHORT.store(int(Id::MapShort).clamp(0, 3) as u8, Relaxed);
    victory_hle::modules::dstorage::BEHIND_TITLE.store(
        dstorage_behind_level(int(Id::TitleFirst), int(Id::LoadsBehind), on(Id::PrioritySafe)),
        Relaxed,
    );
    victory_hle::modules::apu::PRIORITY.store(int(Id::OpusPriority).clamp(0, 3) as u8, Relaxed);
    crate::title_look::tell();
    // The preparation before the first start runs beside what the player does.
    let preparing = std::env::args_os().nth(1).is_some_and(|a| a == "precompile");
    game_first(on(Id::GameFirst) && !preparing);
}

/// The priority class of the process: above normal, or the one it came with.
fn game_first(want: bool) {
    use windows_sys::Win32::System::Threading::{
        ABOVE_NORMAL_PRIORITY_CLASS, GetCurrentProcess, GetPriorityClass, SetPriorityClass,
    };
    /// The class before, while ours is set.
    static BEFORE: Mutex<Option<u32>> = Mutex::new(None);
    let mut before = BEFORE.lock().unwrap_or_else(|e| e.into_inner());
    if want == before.is_some() {
        return;
    }
    // SAFETY: this process, which needs no handle to be closed.
    let (was, set) = unsafe {
        let was = GetPriorityClass(GetCurrentProcess());
        (was, SetPriorityClass(GetCurrentProcess(), before.unwrap_or(ABOVE_NORMAL_PRIORITY_CLASS)) != 0)
    };
    println!("oldwolf game first | on={want} set={set} class_before={was:#x}");
    if set {
        *before = want.then_some(was);
    }
}

fn apply_pending(frame: u64) {
    let changes = std::mem::take(&mut *PENDING.lock().unwrap_or_else(|e| e.into_inner()));
    let mut changed = false;
    for p in changes {
        let slot = &VALUES[p.id as usize];
        if slot.load(Relaxed) == p.value {
            continue;
        }
        if p.id == Id::TinyCapture {
            crate::direct::graphics::native::tiny_capture::reset();
        }
        slot.store(p.value, Relaxed);
        SOURCES[p.id as usize].store(p.source as u8, Relaxed);
        changed = true;
        println!(
            "oldwolf live switch | name={} value={} frame={frame} source={}",
            def(p.id).name,
            p.value,
            p.source.label()
        );
        push_trail(TrailEntry { id: p.id, value: p.value, frame, unix_ms: unix_ms(), source: p.source });
        if matches!(p.source, Source::Menu | Source::Ab) {
            write_file_soon();
        }
    }
    if changed {
        tell();
        GENERATION.fetch_add(1, Relaxed);
    }
    if UNDONE.swap(false, Relaxed) {
        write_file_soon();
    }
}

/// `M` in the menu: tag this frame and the active set in the log.
pub(crate) fn mark() {
    println!("oldwolf live mark | frame={} switches={}", frame(), non_default_text());
}

/// What each switch was before the menu touched it, in this run or in the one
/// whose choices this run started with.
static MENU_BEFORE: Mutex<Vec<(Id, i64)>> = Mutex::new(Vec::new());

fn remember(id: Id) {
    // Taking the settings back does not change the words they are read in.
    if id == Id::MenuLanguage {
        return;
    }
    let mut before = MENU_BEFORE.lock().unwrap_or_else(|e| e.into_inner());
    if !before.iter().any(|b| b.0 == id) {
        before.push((id, int(id)));
    }
}

/// The file still has what [`undo_menu`] took back; the next start reads it.
static UNDONE: AtomicBool = AtomicBool::new(false);

/// Takes back what the menu changed and nothing else. The code defaults would
/// also turn off what the run was started with. Returns how many.
pub(crate) fn undo_menu() -> usize {
    let before = std::mem::take(&mut *MENU_BEFORE.lock().unwrap_or_else(|e| e.into_inner()));
    before.iter().for_each(|&(id, value)| drop(request(id, value, Source::Code)));
    UNDONE.store(!before.is_empty(), Relaxed);
    before.len()
}

#[cfg(test)]
pub(crate) fn reset_all(source: Source) {
    for d in &DEFS {
        if !d.startup_only && int(d.id) != default_value(d.id) {
            let _ = request(d.id, default_value(d.id), source);
        }
    }
}

// ---------------------------------------------------------------------------
// Startup and live file

static INIT: Once = Once::new();

pub(crate) fn live_file_path() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("OLDWOLF_LIVE_FILE") {
        return Some(PathBuf::from(p));
    }
    std::env::current_exe().ok().map(|exe| exe.with_file_name("oldwolf-live.txt"))
}

pub(crate) fn presets_path() -> Option<PathBuf> {
    live_file_path().map(|p| p.with_file_name("oldwolf-presets.txt"))
}

/// Read the env vars (same names and defaults as the old readers) and the
/// player's choices of the last run, and start the live file poller. Call once
/// at startup, before the title is loaded: its first targets are made by these.
pub(crate) fn init() {
    INIT.call_once(|| {
        let mut given = [false; COUNT];
        for d in &DEFS {
            let var = format!("OLDWOLF_{}", d.name);
            let env = std::env::var(&var).ok();
            if env.is_some() {
                given[d.id as usize] = true;
                SOURCES[d.id as usize].store(Source::Env as u8, Relaxed);
            }
            VALUES[d.id as usize].store(parse_env(d.kind, env.as_deref()), Relaxed);
        }
        let path = if std::env::var_os("OLDWOLF_LIVE").is_none_or(|v| v != "0") { live_file_path() } else { None };
        // Before it is read: what is written after that, the poller sees.
        let start = path.as_deref().and_then(modified);
        // Tests run at the defaults, whatever an earlier one left there.
        if let (Some(path), Some(_), false) = (&path, start, cfg!(test)) {
            take_choices(path, &given);
        }
        tell();
        if let Some(path) = path {
            let _ = std::thread::Builder::new()
                .name("oldwolf-live".into())
                .spawn(move || poll_file(path, start));
        }
    });
}

/// The rows of the QUALITY page in the text of a live file, without those the
/// environment has `given`, and what could not be read. Not the DEVELOPER
/// switches: one left on for a test would slow or break every later run.
fn choices(text: &str, given: &[bool; COUNT]) -> (Vec<(Id, i64)>, Vec<String>) {
    let (mut values, errors) = parse_file(text);
    values.retain(|&(id, _)| crate::hud::menu::on_quality_page(id) && !given[id as usize]);
    (values, errors)
}

/// Starts this run with what the player picked in the last one. What can not
/// be read stays at its default.
fn take_choices(path: &std::path::Path, given: &[bool; COUNT]) {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(error) => {
            println!("oldwolf live file | path={} not read at the start: {error}", path.display());
            return;
        }
    };
    let (values, errors) = choices(&text, given);
    let mut taken = String::new();
    for (id, value) in values {
        if int(id) == value {
            continue;
        }
        remember(id);
        VALUES[id as usize].store(value, Relaxed);
        SOURCES[id as usize].store(Source::File as u8, Relaxed);
        let _ = write!(taken, " {}={value}", def(id).name);
    }
    if taken.is_empty() {
        taken.push_str(" none");
    }
    println!("oldwolf live file | path={} choices of the last run:{taken} | lines not read: {}", path.display(), errors.len());
}

fn modified(path: &std::path::Path) -> Option<SystemTime> {
    std::fs::metadata(path).and_then(|m| m.modified()).ok()
}

static WRITE_SOON: AtomicBool = AtomicBool::new(false);
static OWN_WRITE: Mutex<Option<SystemTime>> = Mutex::new(None);

fn write_file_soon() {
    WRITE_SOON.store(true, Relaxed);
}

fn poll_file(path: PathBuf, mut seen: Option<SystemTime>) {
    loop {
        std::thread::sleep(Duration::from_millis(250));
        if WRITE_SOON.swap(false, Relaxed) {
            if std::fs::write(&path, format_file(&snapshot())).is_ok() {
                seen = modified(&path);
                *OWN_WRITE.lock().unwrap_or_else(|e| e.into_inner()) = seen;
            }
            continue;
        }
        let now = modified(&path);
        if now.is_none() || now == seen {
            continue;
        }
        seen = now;
        let Ok(text) = std::fs::read_to_string(&path) else { continue };
        let (changes, errors) = parse_file(&text);
        for e in errors {
            println!("oldwolf live file | error={e}");
        }
        for (id, value) in changes {
            if int(id) != value {
                let _ = request(id, value, Source::File);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Presets: `name: NAME=value NAME=value` lines in oldwolf-presets.txt.

pub(crate) fn parse_presets(text: &str) -> Vec<(String, Vec<(Id, i64)>)> {
    let mut out = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((name, rest)) = line.split_once(':') else { continue };
        let mut values = Vec::new();
        for word in rest.split_whitespace() {
            if let Some((n, v)) = word.split_once('=')
                && let Some(id) = find(n)
                && let Some(v) = parse_value(def(id).kind, v)
            {
                values.push((id, v));
            }
        }
        out.push((name.trim().to_string(), values));
    }
    out
}

/// One preset line for the non-default values of `values`.
pub(crate) fn format_preset(name: &str, values: &[i64; COUNT]) -> String {
    let mut out = format!("{}:", name.trim());
    for d in &DEFS {
        let v = values[d.id as usize];
        if v != default_value(d.id) {
            let _ = write!(out, " {}={v}", d.name);
        }
    }
    out
}

/// Replace or add `name` in the presets text.
pub(crate) fn save_preset_text(text: &str, name: &str, values: &[i64; COUNT]) -> String {
    let mut out = String::new();
    let mut replaced = false;
    for line in text.lines() {
        let is_it = line.split_once(':').is_some_and(|(n, _)| n.trim() == name.trim());
        if is_it && !line.trim_start().starts_with('#') {
            if !replaced {
                out.push_str(&format_preset(name, values));
                out.push('\n');
                replaced = true;
            }
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    if !replaced {
        out.push_str(&format_preset(name, values));
        out.push('\n');
    }
    out
}

/// The full value set a preset stands for: listed values, defaults elsewhere.
pub(crate) fn preset_values(values: &[(Id, i64)]) -> [i64; COUNT] {
    let mut out: [i64; COUNT] = std::array::from_fn(|i| default_of(DEFS[i].kind));
    for (id, v) in values {
        out[*id as usize] = *v;
    }
    out
}

pub(crate) fn save_preset(name: &str) -> std::io::Result<()> {
    let Some(path) = presets_path() else { return Ok(()) };
    let text = std::fs::read_to_string(&path).unwrap_or_default();
    std::fs::write(&path, save_preset_text(&text, name, &snapshot()))
}

pub(crate) fn preset_names() -> Vec<String> {
    presets_path()
        .and_then(|p| std::fs::read_to_string(p).ok())
        .map(|t| parse_presets(&t).into_iter().map(|(n, _)| n).collect())
        .unwrap_or_default()
}

pub(crate) fn load_preset(name: &str) -> bool {
    let Some(text) = presets_path().and_then(|p| std::fs::read_to_string(p).ok()) else { return false };
    let Some((_, values)) = parse_presets(&text).into_iter().find(|(n, _)| n == name) else { return false };
    let target = preset_values(&values);
    // The menu's language is no part of a preset.
    for d in DEFS.iter().filter(|d| d.id != Id::MenuLanguage) {
        if !d.startup_only && int(d.id) != target[d.id as usize] {
            let _ = request(d.id, target[d.id as usize], Source::Menu);
        }
    }
    println!("oldwolf live preset | name={name} switches={}", values.len());
    true
}

// ---------------------------------------------------------------------------
// A/B: alternate one switch every `period`, skip `settle` after each flip,
// keep per-side frame samples (preallocated, no allocation per frame).

#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub(crate) struct Sample {
    pub(crate) wall: f32,
    pub(crate) gpu: f32,
    pub(crate) record: f32,
    pub(crate) submit_wait: f32,
}

pub(crate) const AB_SAMPLES: usize = 8192;

pub(crate) struct Ab {
    pub(crate) id: Id,
    pub(crate) values: [i64; 2],
    pub(crate) period: Duration,
    pub(crate) settle: Duration,
    pub(crate) side: usize,
    since: Instant,
    pub(crate) samples: [Vec<Sample>; 2],
    pub(crate) flips: u32,
    scratch: Vec<f32>,
}

#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub(crate) struct AbStats {
    pub(crate) wall: f32,
    pub(crate) gpu: f32,
    pub(crate) record: f32,
    pub(crate) submit_wait: f32,
    pub(crate) samples: usize,
}

impl Ab {
    /// Side 0 runs `values[0]` first.
    pub(crate) fn new(id: Id, values: [i64; 2], period: Duration, settle: Duration, now: Instant) -> Self {
        Self {
            id,
            values,
            period,
            settle,
            side: 0,
            since: now,
            samples: [Vec::with_capacity(AB_SAMPLES), Vec::with_capacity(AB_SAMPLES)],
            flips: 0,
            scratch: Vec::with_capacity(AB_SAMPLES),
        }
    }

    /// The value to switch to when the current side's period is over.
    pub(crate) fn tick(&mut self, now: Instant) -> Option<i64> {
        if now.duration_since(self.since) < self.period {
            return None;
        }
        self.side ^= 1;
        self.since = now;
        self.flips += 1;
        Some(self.values[self.side])
    }

    pub(crate) fn push(&mut self, now: Instant, sample: Sample) {
        if now.duration_since(self.since) < self.settle {
            return;
        }
        let side = &mut self.samples[self.side];
        if side.len() < AB_SAMPLES {
            side.push(sample);
        }
    }

    fn median(&mut self, side: usize, f: fn(&Sample) -> f32) -> f32 {
        self.scratch.clear();
        self.scratch.extend(self.samples[side].iter().map(f));
        if self.scratch.is_empty() {
            return 0.0;
        }
        let mid = self.scratch.len() / 2;
        let (_, m, _) = self.scratch.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
        *m
    }

    pub(crate) fn stats(&mut self, side: usize) -> AbStats {
        AbStats {
            wall: self.median(side, |s| s.wall),
            gpu: self.median(side, |s| s.gpu),
            record: self.median(side, |s| s.record),
            submit_wait: self.median(side, |s| s.submit_wait),
            samples: self.samples[side].len(),
        }
    }

    pub(crate) fn log_line(&mut self) -> String {
        let a = self.stats(0);
        let b = self.stats(1);
        format!(
            "oldwolf live ab | name={} off_value={} on_value={} off_ms={:.1} on_ms={:.1} delta_ms={:.1} off_gpu={:.1} on_gpu={:.1} off_record={:.1} on_record={:.1} off_submit_wait={:.1} on_submit_wait={:.1} samples={}/{} flips={}",
            def(self.id).name,
            self.values[0],
            self.values[1],
            a.wall,
            b.wall,
            b.wall - a.wall,
            a.gpu,
            b.gpu,
            a.record,
            b.record,
            a.submit_wait,
            b.submit_wait,
            a.samples,
            b.samples,
            self.flips
        )
    }
}

static AB: Mutex<Option<Ab>> = Mutex::new(None);
static AB_ACTIVE: AtomicBool = AtomicBool::new(false);
/// The value the switch had before the A/B run; restored on stop.
static AB_ORIGINAL: AtomicI64 = AtomicI64::new(0);

pub(crate) fn ab_active() -> Option<Id> {
    AB_ACTIVE.load(Relaxed).then(|| AB.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|a| a.id)).flatten()
}

/// The other value an A/B run compares against the default.
pub(crate) fn ab_other(id: Id) -> i64 {
    let d = def(id);
    let cur = int(id);
    let dflt = default_value(id);
    if cur != dflt {
        return cur;
    }
    match d.kind {
        Kind::Bool { .. } => 1 - dflt,
        Kind::Int { min, max, step, .. } => {
            if dflt - step >= min { dflt - step } else { (dflt + step).min(max) }
        }
    }
}

pub(crate) fn ab_start(id: Id, period: Duration) -> bool {
    if def(id).startup_only {
        return false;
    }
    let values = [default_value(id), ab_other(id)];
    AB_ORIGINAL.store(int(id), Relaxed);
    let _ = request(id, values[0], Source::Ab);
    *AB.lock().unwrap_or_else(|e| e.into_inner()) =
        Some(Ab::new(id, values, period, Duration::from_secs(2), Instant::now()));
    AB_ACTIVE.store(true, Relaxed);
    println!("oldwolf live ab start | name={} values={}/{} period_s={}", def(id).name, values[0], values[1], period.as_secs());
    true
}

pub(crate) fn ab_stop() {
    AB_ACTIVE.store(false, Relaxed);
    if let Some(mut ab) = AB.lock().unwrap_or_else(|e| e.into_inner()).take() {
        println!("{}", ab.log_line());
        let _ = request(ab.id, AB_ORIGINAL.load(Relaxed), Source::Ab);
    }
}

pub(crate) fn ab_sample(sample: Sample) {
    if !AB_ACTIVE.load(Relaxed) {
        return;
    }
    if let Some(ab) = AB.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        ab.push(Instant::now(), sample);
    }
}

pub(crate) fn ab_stats() -> Option<(Id, [i64; 2], usize, AbStats, AbStats)> {
    if !AB_ACTIVE.load(Relaxed) {
        return None;
    }
    let mut guard = AB.lock().unwrap_or_else(|e| e.into_inner());
    let ab = guard.as_mut()?;
    let a = ab.stats(0);
    let b = ab.stats(1);
    Some((ab.id, ab.values, ab.side, a, b))
}

fn ab_tick(now: Instant) {
    let mut guard = AB.lock().unwrap_or_else(|e| e.into_inner());
    let Some(ab) = guard.as_mut() else { return };
    if let Some(value) = ab.tick(now) {
        let id = ab.id;
        if ab.flips % 2 == 0 {
            println!("{}", ab.log_line());
        }
        drop(guard);
        let _ = request(id, value, Source::Ab);
    }
}

#[cfg(test)]
pub(crate) fn set_for_test(id: Id, value: i64) {
    VALUES[id as usize].store(value, Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_defs_match_ids() {
        for (i, d) in DEFS.iter().enumerate() {
            assert_eq!(d.id as usize, i, "{}", d.name);
        }
    }

    #[test]
    fn live_env_init_matches_old_readers() {
        let on = Kind::Bool { default_on: true };
        let off = Kind::Bool { default_on: false };
        // is_none_or(v != "0")
        assert_eq!(parse_env(on, None), 1);
        assert_eq!(parse_env(on, Some("0")), 0);
        assert_eq!(parse_env(on, Some("1")), 1);
        assert_eq!(parse_env(on, Some("yes")), 1);
        // is_some_and(v == "1")
        assert_eq!(parse_env(off, None), 0);
        assert_eq!(parse_env(off, Some("1")), 1);
        assert_eq!(parse_env(off, Some("2")), 0);
        // ring: trim, parse usize, default 6, clamp 1..=6
        let ring = def(Id::AsyncRingDepth).kind;
        assert_eq!(parse_env(ring, None), 6);
        assert_eq!(parse_env(ring, Some(" 3 ")), 3);
        assert_eq!(parse_env(ring, Some("0")), 1);
        assert_eq!(parse_env(ring, Some("99")), 6);
        assert_eq!(parse_env(ring, Some("x")), 6);
        // world mesh: no trim, default 64
        let world = def(Id::WorldMeshDrawsPerSubmit).kind;
        assert_eq!(parse_env(world, Some(" 8")), 64);
        assert_eq!(parse_env(world, Some("8")), 8);
        assert_eq!(parse_env(world, Some("0")), 0);
        // smart mesh: trim, default 512, negative -> default
        let smart = def(Id::SmartMeshMaxPerSubmit).kind;
        assert_eq!(parse_env(smart, Some(" 128 ")), 128);
        assert_eq!(parse_env(smart, Some("-5")), 512);
    }

    #[test]
    fn live_file_parse() {
        let (changes, errors) = parse_file(
            "# c\nSAME_COPY_WAW=1\nOLDWOLF_FAST_DISCOVERY=off\nasync_ring_depth = 3 # x\nNOPE=1\nWAIT_DIAG=maybe\n",
        );
        assert_eq!(
            changes,
            vec![(Id::SameCopyWaw, 1), (Id::FastDiscovery, 0), (Id::AsyncRingDepth, 3)]
        );
        assert_eq!(errors.len(), 2);
        let text = format_file(&preset_values(&[(Id::PassStats, 1)]));
        let (back, errors) = parse_file(&text);
        assert!(errors.is_empty());
        assert_eq!(back.len(), COUNT);
        assert!(back.contains(&(Id::PassStats, 1)));
    }

    #[test]
    fn live_choices_of_the_last_run() {
        let mut given = [false; COUNT];
        let text = "# c\nUPSCALER=1\nRENDER_SCALE=50\nFRAME_GEN=2\nPASS_STATS=1\nASYNC_RING_DEPTH=3\nMENU_LANGUAGE=2\nLOOK_TREES=x\nLOOK_VEH";
        let (values, errors) = choices(text, &given);
        let picked = [(Id::Upscaler, 1), (Id::RenderScale, 50), (Id::FrameGen, 2), (Id::MenuLanguage, 2)];
        assert_eq!(values, picked);
        assert_eq!(errors.len(), 2);
        given[Id::RenderScale as usize] = true;
        assert_eq!(choices(text, &given).0, [picked[0], picked[2], picked[3]], "the environment wins");
        // What a power cut can leave of the file.
        assert!(choices("\0\0\0\0", &given).0.is_empty());
        let ours = format_file(&preset_values(&[(Id::Upscaler, 1), (Id::PassStats, 1)]));
        let (values, errors) = choices(&ours, &[false; COUNT]);
        assert!(errors.is_empty() && values.contains(&(Id::Upscaler, 1)));
        assert!(!values.iter().any(|v| v.0 == Id::PassStats), "a DEVELOPER switch came back");
    }

    #[test]
    fn live_frame_boundary_apply_and_refusal() {
        // Uses a switch no other test reads.
        let id = Id::ReachableLabelProducers;
        set_for_test(id, 0);
        request(id, 1, Source::File).unwrap();
        assert!(!on(id), "applies only at the frame boundary");
        frame_boundary();
        assert!(on(id));
        assert_eq!(source(id), Source::File);
        assert!(trail().iter().any(|e| e.id == id && e.value == 1));
        assert!(trail_text().contains("REACHABLE_LABEL_PRODUCERS = 1"));
        request(id, 0, Source::Menu).unwrap();
        frame_boundary();
        assert!(!on(id));
    }

    #[test]
    fn live_startup_only_refused() {
        let before = int(Id::AsyncRingDepth);
        assert_eq!(request(Id::AsyncRingDepth, 2, Source::File), Err(Refused::StartupOnly));
        assert_eq!(request(Id::DeferGpuOnlyReadback, 1, Source::Menu), Err(Refused::StartupOnly));
        frame_boundary();
        assert_eq!(int(Id::AsyncRingDepth), before);
        assert!(!ab_start(Id::AsyncRingDepth, Duration::from_secs(10)));
    }

    #[test]
    fn live_trail_keeps_last_16() {
        for i in 0..40 {
            push_trail(TrailEntry { id: Id::PassStats, value: i, frame: i as u64, unix_ms: 0, source: Source::Menu });
        }
        let t = trail();
        assert_eq!(t.len(), TRAIL_LEN);
        assert_eq!(t.last().unwrap().value, 39);
        assert!(trail_text().contains("PASS_STATS = 39"));
    }

    #[test]
    fn live_ab_alternates_and_takes_side_medians() {
        let t0 = Instant::now();
        let s = |n: u64| t0 + Duration::from_millis(n);
        let mut ab = Ab::new(Id::PassStats, [0, 1], Duration::from_secs(10), Duration::from_secs(2), t0);
        let mut flips = Vec::new();
        // 40 s at 100 ms per frame; side 0 frames cost 100 ms, side 1 cost 80 ms.
        for ms in (0..40_000u64).step_by(100) {
            if let Some(v) = ab.tick(s(ms)) {
                flips.push((ms, v));
            }
            let wall = if ab.side == 0 { 100.0 } else { 80.0 };
            ab.push(s(ms), Sample { wall, gpu: wall / 2.0, record: 30.0, submit_wait: wall - 50.0 });
        }
        assert_eq!(flips, vec![(10_000, 1), (20_000, 0), (30_000, 1)]);
        let a = ab.stats(0);
        let b = ab.stats(1);
        assert_eq!(a.wall, 100.0);
        assert_eq!(b.wall, 80.0);
        assert_eq!(b.gpu, 40.0);
        // 2 s settle skipped after each start/flip: 80 kept frames per 10 s side.
        assert_eq!(a.samples, 160);
        assert_eq!(b.samples, 160);
        let line = ab.log_line();
        assert!(line.contains("off_ms=100.0 on_ms=80.0 delta_ms=-20.0"), "{line}");
    }

    #[test]
    fn live_preset_round_trip() {
        let mut values = preset_values(&[]);
        values[Id::SameCopyNoDrain as usize] = 1;
        values[Id::WorldMeshDrawsPerSubmit as usize] = 128;
        values[Id::FastDiscovery as usize] = 0;
        let text = save_preset_text("# presets\nsafe:\n", "fps37", &values);
        let text = save_preset_text(&text, "fps37", &values);
        assert_eq!(text.matches("fps37:").count(), 1);
        let presets = parse_presets(&text);
        assert_eq!(presets.len(), 2);
        let (name, list) = &presets[1];
        assert_eq!(name, "fps37");
        assert_eq!(preset_values(list), values);
        assert_eq!(preset_values(&presets[0].1), preset_values(&[]));
    }

    #[test]
    fn live_read_cost_vs_oncelock() {
        use std::hint::black_box;
        use std::sync::OnceLock;
        static OLD: OnceLock<bool> = OnceLock::new();
        let n = 50_000_000u64;
        let old = || *OLD.get_or_init(|| std::env::var_os("OLDWOLF_NOT_SET_LIVE_BENCH").is_none_or(|v| v != "0"));
        let mut acc = 0u64;
        let t = Instant::now();
        for _ in 0..n {
            acc += black_box(old()) as u64;
        }
        let old_ns = t.elapsed().as_secs_f64() * 1e9 / n as f64;
        let t = Instant::now();
        for _ in 0..n {
            acc += black_box(on(black_box(Id::FoldUavBarriers))) as u64;
        }
        let live_ns = t.elapsed().as_secs_f64() * 1e9 / n as f64;
        println!("live read cost | oncelock_ns={old_ns:.3} live_ns={live_ns:.3} reads={n} acc={acc}");
    }

    #[test]
    fn priority_safe_caps_dstorage_behind_level() {
        assert_eq!(dstorage_behind_level(0, 2, false), 2);
        assert_eq!(dstorage_behind_level(2, 0, false), 2);
        assert_eq!(dstorage_behind_level(0, 2, true), 1);
        assert_eq!(dstorage_behind_level(2, 2, true), 1);
        assert_eq!(dstorage_behind_level(0, 1, true), 1);
        assert_eq!(dstorage_behind_level(0, 0, true), 0);
    }
}
