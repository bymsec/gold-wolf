//! Texture write tracking for core memory (`OLDWOLF_CORE_MEMORY=1`,
//! `OLDWOLF_CORE_TEXTURES` not `0`): a texture whose bytes live in a core
//! section is detiled by the GPU straight from that section, and again only
//! when something wrote its bytes since. What writes them, and how each is
//! seen without looking every frame:
//! - the title's streaming (DirectStorage, `ReadFile`, `fread`): the host
//!   brackets those writes with `HostWrite*` events ([`host_write`]), which
//!   open the pages and mark the texture first;
//! - the title's own CPU stores: a clean texture's pages are read-only, and
//!   the first store faults once ([`fault`]): pages back to read-write,
//!   texture marked;
//! - the GPU: the texture's own GPU-written path (unchanged).
//! Per frame a bound texture costs two atomic loads ([`Watch::dirty`]).

use std::{
    sync::{
        Arc, Mutex, OnceLock, RwLock, Weak,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::{AcqRel, Acquire, Relaxed, Release}},
    },
};

use windows_sys::Win32::{
    Foundation::EXCEPTION_ACCESS_VIOLATION,
    System::{
        Diagnostics::Debug::{AddVectoredExceptionHandler, EXCEPTION_POINTERS},
        Memory::{MEMORY_BASIC_INFORMATION, PAGE_PROTECTION_FLAGS, PAGE_READONLY, PAGE_READWRITE, VirtualProtect, VirtualQuery},
    },
};

#[path = "by_length.rs"]
mod by_length;
#[path = "by_block.rs"]
mod by_block;
use by_block::Watches;
#[path = "page_look.rs"]
pub(crate) mod page_look;
use page_look::{Part, timed};

const PAGE: u64 = 4096;

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    super::core_memory::enabled()
        && *ON.get_or_init(|| std::env::var_os("OLDWOLF_CORE_TEXTURES").is_none_or(|v| v != "0"))
}

/// One texture's bytes: `writes` counts marks, `seen` the count at its last
/// detile; `armed` while its pages are read-only.
pub(crate) struct Watch {
    start: u64,
    end: u64,
    writes: AtomicU64,
    seen: AtomicU64,
    armed: AtomicBool,
    /// Held while the pages change their protection: who finds them on their way
    /// to read-write waits here, for the kernel cannot write into read-only ones.
    /// Taken after `ACTIVE`, never before.
    gate: Mutex<()>,
    /// The title changed the pages' protection, or they went away: not
    /// armed, dirty, until a detile finds them read-write again.
    released: AtomicBool,
    /// A detile found released pages not read-write: the texture goes back
    /// to the old checks for good.
    abandoned: AtomicBool,
    /// It only counts: no page changes its protection for it.
    quiet: bool,
    /// Who hears of it when the host has loaded something there, see
    /// [`take_loaded`].
    owner: OnceLock<Owner>,
    /// Its entries in `PHYS_WATCHES`.
    listed: Mutex<Vec<(u64, u64, u64)>>,
    /// Title mapping epoch at the last physical span index (`u64::MAX` = unindexed).
    phys_epoch: AtomicU64,
}

static PHYS_SKIPPED: AtomicU64 = AtomicU64::new(0);

/// How often the bytes of a watch were written, for who has many of them to look
/// at: one read, and the watch goes when its texture does.
pub(crate) struct Count(Weak<Watch>);

impl Count {
    pub(crate) fn of(watch: &Arc<Watch>) -> Self {
        Self(Arc::downgrade(watch))
    }

    /// As [`Watch::version`]. It stands still once the watch is gone.
    pub(crate) fn now(&self) -> u64 {
        // SAFETY: made from a living watch, so it points to one, whose memory
        // stays while a `Weak` does. Dropping a watch leaves this number as it
        // is, and nobody writes there any more.
        unsafe { &*std::ptr::addr_of!((*self.0.as_ptr()).writes) }.load(Acquire)
    }
}

pub(crate) type Owner = Weak<dyn std::any::Any + Send + Sync>;

/// Owners of watches whose bytes the host has loaded since somebody asked
/// (`TEXTURE_WRITTEN`). One can be in it more than once.
static LOADED: Mutex<Vec<Owner>> = Mutex::new(Vec::new());
static ANY_LOADED: AtomicBool = AtomicBool::new(false);
/// More than that is no use to anybody: use bits find them all.
const LOADED_AT_MOST: usize = 1 << 16;

/// `(0, start, watch_ptr) -> (end, Weak<Watch>)`.
static WATCHES: RwLock<Watches<Watch>> = RwLock::new(Watches::new());
/// Physical section spans `(generation, phys_start, watch_ptr) -> (phys_end, Weak<Watch>)`
/// so physical page aliases (e.g. `CopyPageMappingsBatchX` pool VA <-> tiled texture VA)
/// are detected and invalidated alongside virtual-address lookups.
static PHYS_WATCHES: RwLock<Watches<Watch>> = RwLock::new(Watches::new());
/// Entries at which `WATCHES` and `PHYS_WATCHES` are next cleared of dead ones.
static CLEAN_AT: AtomicUsize = AtomicUsize::new(0);
static PHYS_CLEAN_AT: AtomicUsize = AtomicUsize::new(0);
/// Longest watch, to bound the search left of an address.
static LONGEST: AtomicU64 = AtomicU64::new(0);
static PHYS_LONGEST: AtomicU64 = AtomicU64::new(0);
/// Host writes in flight: no watch over them is re-armed until they end.
static ACTIVE: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
/// Of those so many have ended.
static ENDED: AtomicU64 = AtomicU64::new(0);

pub(crate) static FAULTS: AtomicU64 = AtomicU64::new(0);
pub(crate) static STREAM_MARKS: AtomicU64 = AtomicU64::new(0);
pub(crate) static DETILES: AtomicU64 = AtomicU64::new(0);
pub(crate) static REARM_NS: AtomicU64 = AtomicU64::new(0);
pub(crate) static REFUSED: AtomicU64 = AtomicU64::new(0);

/// Refused protects by cause, for the first lines that name one.
pub(crate) static REFUSED_SPANS: AtomicU64 = AtomicU64::new(0);

/// Protects `start..end` one allocation at a time: `VirtualProtect` takes
/// only pages of one allocation (one view), and a texture often spans the
/// views of several 64 KiB physical page runs (was: error 87, `tex_refused`).
/// On a piece that will not take it, the pieces done go back to read-write.
/// Where they are to be read-write, the rest of them still get it: nobody comes
/// back for what lies behind a page that is gone.
fn protect(start: u64, end: u64, protection: PAGE_PROTECTION_FLAGS) -> bool {
    let mut old: PAGE_PROTECTION_FLAGS = 0;
    // Most lie in one view. Over more than one it changes nothing and says no.
    // SAFETY: as below.
    if unsafe { VirtualProtect(start as *const _, (end - start) as usize, protection, &mut old) } != 0 {
        return true;
    }
    let mut done: Vec<(u64, u64)> = Vec::new();
    let mut all = true;
    let mut at = start;
    while at < end {
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: plain query of our own address space.
        let piece_end = if unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) } == 0 {
            end
        } else {
            (info.BaseAddress as u64 + info.RegionSize as u64).min(end)
        };
        let mut old: PAGE_PROTECTION_FLAGS = 0;
        // SAFETY: pages of a core section view the watch checked when made.
        if unsafe { VirtualProtect(at as *const _, (piece_end - at) as usize, protection, &mut old) } == 0 {
            let error = std::io::Error::last_os_error();
            if REFUSED_SPANS.fetch_add(1, Relaxed) < 8 {
                eprintln!(
                    "oldwolf core texture protect refused | {start:#x}..{end:#x} piece {at:#x}..{piece_end:#x} state={:#x} protect={:#x} type={:#x} alloc_base={:#x} | {error}",
                    info.State, info.Protect, info.Type, info.AllocationBase as u64
                );
            }
            if protection == PAGE_READWRITE {
                all = false;
                at = piece_end;
                continue;
            }
            for &(s, e) in &done {
                let mut old: PAGE_PROTECTION_FLAGS = 0;
                // SAFETY: as above; undoing our own change.
                unsafe { VirtualProtect(s as *const _, (e - s) as usize, PAGE_READWRITE, &mut old) };
            }
            return false;
        }
        done.push((at, piece_end));
        at = piece_end;
    }
    all
}

fn page_range(start: u64, end: u64) -> (u64, u64) {
    (start & !(PAGE - 1), end.next_multiple_of(PAGE))
}

/// Whether all of the range is committed read-write (the only pages a watch
/// may turn read-only and back).
fn all_read_write(start: u64, end: u64) -> bool {
    page_look::all_with(start, end, |protection| protection == PAGE_READWRITE)
}

/// `WATCH_SHARED`: a texture made again where its old object still lives finds
/// the pages read-only from that one's watch. It got none of its own, and the
/// processor read its bytes for each copy.
fn shared() -> bool {
    crate::live::int(crate::live::Id::WatchShared) == 1
}

/// `WATCH_SHARED=2`: small textures lie in one page with their neighbours, so
/// watches may have some of their pages in common. A page is read-only while any
/// armed watch lies over it, and a store into it marks all of those.
fn wide() -> bool {
    crate::live::int(crate::live::Id::WatchShared) == 2
}

/// Watches with common pages were made, and there may be some for as long as
/// the title runs.
static COMMON: AtomicBool = AtomicBool::new(false);

fn common() -> bool {
    COMMON.load(Acquire) || wide()
}

/// With [`common`]: held while pages change their protection for a watch and
/// while it is looked up who else needs them read-only. Taken after the gate of
/// a watch. No watch may go while it is held, for the last one of it comes here.
static PAGES: Mutex<()> = Mutex::new(());

/// Where armed watches lie in `start..end`, in order. All that were looked at
/// go into `keep`, which must outlive the hold of [`PAGES`].
fn armed_in(start: u64, end: u64, keep: &mut Vec<Arc<Watch>>) -> Vec<(u64, u64)> {
    let mut armed = Vec::new();
    over(start, end, |watch| {
        // One found by its section can lie at other addresses.
        if watch.armed.load(Acquire) && watch.start < end && watch.end > start {
            armed.push((watch.start.max(start), watch.end.min(end)));
        }
        keep.push(watch.clone());
    });
    armed.sort_unstable();
    armed
}

/// What of `start..end` is in none of `ranges`, which are in order.
fn outside(start: u64, end: u64, ranges: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut pieces = Vec::new();
    let mut at = start;
    for &(from, to) in ranges {
        if from > at {
            pieces.push((at, from));
        }
        at = at.max(to);
    }
    if at < end {
        pieces.push((at, end));
    }
    pieces
}

/// The pages of a watch that is no longer armed go read-write, but for those
/// another one needs. With [`PAGES`] held; returns what is open.
fn open_own(start: u64, end: u64, keep: &mut Vec<Arc<Watch>>) -> Vec<(u64, u64)> {
    let mut pieces = outside(start, end, &armed_in(start, end, keep));
    pieces.retain(|&(from, to)| protect(from, to, PAGE_READWRITE));
    pieces
}

fn still_armed(watch: &Weak<Watch>) -> bool {
    // SAFETY: as in `Count::now`.
    unsafe { &*std::ptr::addr_of!((*watch.as_ptr()).armed) }.load(Acquire)
}

/// Whether an armed watch over this address is on its way out: it is found no
/// more, and its pages are open in a moment.
fn going(address: u64) -> bool {
    going_in(address, address + 1)
}

fn going_in(start: u64, end: u64) -> bool {
    let mut hit = false;
    let reach = (!crate::live::on(crate::live::Id::WatchByLength)).then(|| LONGEST.load(Relaxed));
    WATCHES.read().unwrap_or_else(|e| e.into_inner()).near(0, start, end, reach, |_, weak| {
        hit |= weak.strong_count() == 0 && still_armed(weak);
    });
    hit
}

/// Times [`once_gone`] had to wait.
pub(crate) static WAITED_GOING: AtomicU64 = AtomicU64::new(0);

/// `may` again while it says no and a watch over these pages is on its way out:
/// whoever looked at it last lets it go on a thread of its own, and its pages
/// are read-only for nobody until then. Not for long, whatever holds it up.
fn once_gone<E>(start: u64, end: u64, may: impl Fn() -> Result<(), E>) -> Result<(), E> {
    let mut said = may();
    if said.is_err() && going_in(start, end) {
        WAITED_GOING.fetch_add(1, Relaxed);
        let began = std::time::Instant::now();
        while said.is_err() && began.elapsed().as_millis() < 5 {
            let still = going_in(start, end);
            std::thread::yield_now();
            said = may();
            if !still {
                break;
            }
        }
    }
    said
}

/// A store faulted and no watch was found over it. Whether there was one a
/// moment ago, or is one since: then the store is to be tried again.
fn again(address: u64) -> bool {
    let (start, end) = page_range(address, address + 1);
    let mut keep = Vec::new();
    let _pages = PAGES.lock().unwrap_or_else(|e| e.into_inner());
    all_read_write(start, end) || !armed_in(start, end, &mut keep).is_empty() || going(address)
}

/// `WATCH_TAKES`: pages that are read-only for the watch over copied bytes go
/// to a texture's own. Each tells the other of pages it opens.
fn takes() -> bool {
    crate::live::on(crate::live::Id::WatchTakes)
}

/// Pages of a watch are open again: who took them for the title's own
/// read-only ones hears of it.
fn opened_here(start: u64, end: u64) {
    if takes() {
        crate::copy_backing::write_watch::no_longer_read_only(start, end);
    }
}

/// The watch over copied bytes opened pages for a store, and the title goes on:
/// the fault does not come here.
pub(crate) fn opened(start: u64, end: u64) {
    if !takes() {
        return;
    }
    if common() {
        let mut found = Vec::new();
        over(start, end, |watch| found.push(watch.clone()));
        found.iter().for_each(|watch| watch.mark());
        return;
    }
    over(start, end, |watch| {
        watch.writes.fetch_add(1, AcqRel);
        if !watch.quiet && watch.armed.swap(false, AcqRel) {
            protect(watch.start, watch.end, PAGE_READWRITE);
        }
    });
}

/// Whether an armed watch lies over exactly these pages: what opens them for
/// the one marks the other.
fn twin(start: u64, end: u64) -> bool {
    let mut hit = false;
    over(start, end, |watch| hit |= (watch.start, watch.end) == (start, end) && watch.armed.load(Acquire));
    hit
}

/// Single-pass version of [`may_arm`] when `FAST_CORE_WATCH` is enabled.
/// Returns `Ok(())` when the range may be armed, or `Err(why)` matching
/// `WATCHED[why]` (`1` = read-only for another watch, `2` = not readable,
/// `3` = read-only for unknown reason) without repeating `VirtualQuery` walks.
fn may_arm_fast(start: u64, end: u64) -> Result<(), usize> {
    once_gone(start, end, || may_arm_fast_now(start, end))
}

fn may_arm_fast_now(start: u64, end: u64) -> Result<(), usize> {
    let Some(ro) = page_look::scan_rw_or_ro(start, end) else {
        return Err(2);
    };
    if ro.is_empty() {
        return Ok(());
    }
    if wide() {
        let mut keep = Vec::new();
        let _pages = PAGES.lock().unwrap_or_else(|e| e.into_inner());
        let armed = armed_in(start, end, &mut keep);
        let fits = !armed.is_empty()
            && ro.iter().all(|&(a, b)| {
                let gaps = outside(a, b, &armed);
                gaps.is_empty() || gaps.iter().all(|&(from, to)| all_read_write(from, to))
            });
        if fits {
            COMMON.store(true, Release);
            WATCHED[0].fetch_add(1, Relaxed);
            return Ok(());
        }
        return Err(if !armed.is_empty() || armed_over(start, end - start) { 1 } else { 3 });
    }
    if shared() && twin(start, end) {
        WATCHED[0].fetch_add(1, Relaxed);
        return Ok(());
    }
    Err(if armed_over(start, end - start) { 1 } else { 3 })
}

/// Whether a watch may turn these pages read-only and back.
fn may_arm(start: u64, end: u64) -> bool {
    once_gone(start, end, || if may_arm_now(start, end) { Ok(()) } else { Err(()) }).is_ok()
}

fn may_arm_now(start: u64, end: u64) -> bool {
    if all_read_write(start, end) {
        return true;
    }
    if wide() {
        let mut keep = Vec::new();
        let _pages = PAGES.lock().unwrap_or_else(|e| e.into_inner());
        let armed = armed_in(start, end, &mut keep);
        let fits = !armed.is_empty()
            && all_readable(start, end)
            && outside(start, end, &armed).iter().all(|&(from, to)| all_read_write(from, to));
        if fits {
            COMMON.store(true, Release);
            WATCHED[0].fetch_add(1, Relaxed);
        }
        return fits;
    }
    let with_twin = shared() && all_readable(start, end) && twin(start, end);
    if with_twin {
        WATCHED[0].fetch_add(1, Relaxed);
    }
    with_twin
}

/// Watches had beside a twin or with common pages; refused over pages read-only for another
/// texture's watch, over other pages; refused over pages read-only for nobody
/// here knows whom; pages taken from the watch over copied bytes.
pub(crate) static WATCHED: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

fn all_readable(start: u64, end: u64) -> bool {
    page_look::all_with(start, end, |protection| protection == PAGE_READWRITE || protection == PAGE_READONLY)
}

fn install() {
    static ONCE: OnceLock<bool> = OnceLock::new();
    ONCE.get_or_init(|| {
        // SAFETY: process-wide handler, never removed.
        unsafe { !AddVectoredExceptionHandler(1, Some(fault)).is_null() }
    });
}

/// A watch over the texture's bytes, dirty until its first detile; `None`
/// when they are not all core read-write pages (the old path keeps them).
pub(crate) fn watch(address: u64, size: u64) -> Option<Arc<Watch>> {
    enter(address, size, false)
}

/// A count of the writes to these bytes the host brackets, and of the title's
/// stores into pages that are read-only for a watch: for who only looks at the
/// bytes and leaves the pages as they are. So it can be had where another
/// texture watches.
pub(crate) fn listen(address: u64, size: u64) -> Option<Arc<Watch>> {
    enter(address, size, true)
}

/// Result of single-pass [`watch_or_listen`] (`TAIL_WATCH_ONCE`).
pub(crate) enum TailEnter {
    /// Full writable watch armed over the entire range.
    Watch(Arc<Watch>),
    /// Pages are readable but read-only; quiet listener registered over the full range.
    Ear(Arc<Watch>),
    /// Pages are readable but read-only, and no ear listener was requested.
    ReadOnly,
    /// Range is not readable (e.g. unmapped large mips).
    Unreadable,
}

/// Single-pass watch/listen entry for `make_tail` (`TAIL_WATCH_ONCE`): avoids
/// repeating `VirtualQuery` and `hot::written` when full-range watch fails due
/// to read-only pages and falls back to tail + ear listeners.
pub(crate) fn watch_or_listen(address: u64, size: u64, want_ear: bool) -> TailEnter {
    if size == 0 {
        return TailEnter::Unreadable;
    }
    let Some(end_addr) = address.checked_add(size) else {
        return TailEnter::Unreadable;
    };
    let (start, end) = page_range(address, end_addr);
    let make_way = || super::core_memory::hot::written(start, end, super::core_memory::hot::Cause::Texture);
    timed(Part::Way, || {
        make_way();
        if takes() && crate::copy_backing::write_watch::any_protected(start, end) {
            WATCHED[4].fetch_add(1, Relaxed);
            crate::copy_backing::write_watch::give_up(start, end);
        }
    });
    match may_arm_fast(start, end) {
        Ok(()) => TailEnter::Watch(finish_enter(start, end, false)),
        Err(2) => {
            WATCHED[2].fetch_add(1, Relaxed);
            TailEnter::Unreadable
        }
        Err(why) => {
            WATCHED[why].fetch_add(1, Relaxed);
            if want_ear {
                TailEnter::Ear(finish_enter(start, end, true))
            } else {
                TailEnter::ReadOnly
            }
        }
    }
}

/// Registers a quiet listener over a sub-range `[address, address + size)`
/// whose readability and `hot::written` eviction were just established by
/// [`watch_or_listen`] on a covering range.
pub(crate) fn listen_known_readable(address: u64, size: u64) -> Option<Arc<Watch>> {
    if size == 0 {
        return None;
    }
    let (start, end) = page_range(address, address.checked_add(size)?);
    Some(finish_enter(start, end, true))
}

fn finish_enter(start: u64, end: u64, quiet: bool) -> Arc<Watch> {
    let make_way = || super::core_memory::hot::written(start, end, super::core_memory::hot::Cause::Texture);
    install();
    page_look::made();
    let watch = Arc::new(Watch { start, end, writes: AtomicU64::new(1), seen: AtomicU64::new(0), armed: AtomicBool::new(false), gate: Mutex::new(()), released: AtomicBool::new(false), abandoned: AtomicBool::new(false), quiet, owner: OnceLock::new(), listed: Mutex::default(), phys_epoch: AtomicU64::new(u64::MAX) });
    let ptr = Arc::as_ptr(&watch) as usize;
    let key = (0, start, ptr);
    timed(Part::List, || {
        let mut watches = WATCHES.write().unwrap_or_else(|e| e.into_inner());
        if !keep_index() || clean_due(&CLEAN_AT, watches.len()) {
            // One on its way out opens its pages last: the fault handler asks for it.
            watches.clean_but(still_armed);
            clean_next(&CLEAN_AT, watches.len());
        }
        // First, or who looks at once does not search far enough left for it.
        LONGEST.fetch_max(end - start, Relaxed);
        watches.insert(key, end, Arc::downgrade(&watch), by_blocks());
    });
    // One that moved meanwhile; from here on `settled` says no.
    timed(Part::Way, make_way);
    timed(Part::Sections, || index_watch_phys(&watch));
    watch
}

fn enter(address: u64, size: u64, quiet: bool) -> Option<Arc<Watch>> {
    if size == 0 {
        return None;
    }
    let (start, end) = page_range(address, address.checked_add(size)?);
    // Pages held in VRAM are read-only by `hot`: they go home first.
    let make_way = || super::core_memory::hot::written(start, end, super::core_memory::hot::Cause::Texture);
    timed(Part::Way, || {
        make_way();
        if !quiet && takes() && crate::copy_backing::write_watch::any_protected(start, end) {
            WATCHED[4].fetch_add(1, Relaxed);
            crate::copy_backing::write_watch::give_up(start, end);
        }
    });
    if quiet {
        if !all_readable(start, end) {
            return None;
        }
    } else if crate::live::on(crate::live::Id::FastCoreWatch) {
        if let Err(why) = may_arm_fast(start, end) {
            WATCHED[why].fetch_add(1, Relaxed);
            return None;
        }
    } else if !may_arm(start, end) {
        let why = if !all_readable(start, end) { 2 } else if armed_over(start, end - start) { 1 } else { 3 };
        WATCHED[why].fetch_add(1, Relaxed);
        return None;
    }
    Some(finish_enter(start, end, quiet))
}

fn index_watch_phys(watch: &Arc<Watch>) {
    let epoch = super::mapping_epoch();
    let mut spans = super::copy_physical_spans(watch.start, watch.end.saturating_sub(watch.start));
    spans.retain(|&(gen_id, s, e)| gen_id != 0 && e > s);
    list_phys(&PHYS_WATCHES, &PHYS_CLEAN_AT, watch, spans, keep_index());
    watch.phys_epoch.store(epoch, Release);
}

/// `CORE_TEX_INDEX`: a texture that is made again nearly always lies where it
/// did. Its entries stay then, and else only its own are taken out: walking
/// all of them, with every recorder and host write waiting, was a third of
/// the frame while the title streamed (core2-41).
fn keep_index() -> bool {
    crate::live::on(crate::live::Id::CoreTexIndex)
}

/// `WATCH_BY_BLOCK`, see [`by_block`].
fn by_blocks() -> bool {
    crate::live::on(crate::live::Id::WatchByBlock)
}

/// Dead entries go when the table has doubled since the last time.
fn clean_due(at: &AtomicUsize, len: usize) -> bool {
    len >= at.load(Relaxed)
}

fn clean_next(at: &AtomicUsize, len: usize) {
    at.store((2 * len).max(1024), Relaxed);
}

fn list_phys(table: &RwLock<Watches<Watch>>, clean_at: &AtomicUsize, watch: &Arc<Watch>, spans: Vec<(u64, u64, u64)>, keep: bool) {
    let mut listed = watch.listed.lock().unwrap_or_else(|e| e.into_inner());
    if keep && *listed == spans {
        return;
    }
    let ptr = Arc::as_ptr(watch) as usize;
    let mut phys = table.write().unwrap_or_else(|e| e.into_inner());
    if keep {
        for &(gen_id, s, e) in &*listed {
            phys.remove(&(gen_id, s, ptr), e);
        }
        if clean_due(clean_at, phys.len()) {
            phys.clean(|_| true);
            clean_next(clean_at, phys.len());
        }
    } else {
        phys.clean(|p| p != ptr);
    }
    for &(gen_id, s, e) in &spans {
        phys.insert((gen_id, s, ptr), e, Arc::downgrade(watch), by_blocks());
        PHYS_LONGEST.fetch_max(e - s, Relaxed);
    }
    *listed = spans;
}

fn refresh_watch_phys(watch: &Watch) {
    let ptr = (watch as *const Watch).addr();
    let weak = {
        let watches = WATCHES.read().unwrap_or_else(|e| e.into_inner());
        watches.get(&(0, watch.start, ptr), watch.end).cloned()
    };
    if let Some(weak) = weak
        && let Some(arc) = weak.upgrade()
    {
        index_watch_phys(&arc);
    }
}

/// Every live watch over `start..end` (virtual address OR physical section alias).
fn over(start: u64, end: u64, mut each: impl FnMut(&Arc<Watch>)) {
    // Let go behind the locks: the last one of a watch looks here again.
    let mut seen: Vec<Arc<Watch>> = Vec::new();
    let one_reach = !crate::live::on(crate::live::Id::WatchByLength);
    {
        let watches = WATCHES.read().unwrap_or_else(|e| e.into_inner());
        watches.near(0, start, end, one_reach.then(|| LONGEST.load(Relaxed)), |_, weak| {
            if let Some(watch) = weak.upgrade() {
                each(&watch);
                seen.push(watch);
            }
        });
    }
    let phys_longest = PHYS_LONGEST.load(Relaxed);
    if phys_longest != 0 && end > start {
        let spans = super::copy_physical_spans(start, end - start);
        if spans.iter().any(|&(g, s, e)| g != 0 && e > s) {
            let phys = PHYS_WATCHES.read().unwrap_or_else(|e| e.into_inner());
            for (gen_id, ps, pe) in spans {
                if gen_id == 0 || pe <= ps {
                    continue;
                }
                phys.near(gen_id, ps, pe, one_reach.then_some(phys_longest), |ptr, weak| {
                    if !seen.iter().any(|seen| Arc::as_ptr(seen) as usize == ptr)
                        && let Some(watch) = weak.upgrade()
                    {
                        each(&watch);
                        seen.push(watch);
                    }
                });
            }
        }
    }
}

/// Whether any live placed-texture watch overlaps `[address, address + size)`
/// by virtual address or physical section alias.
/// Runs `f` while no host write can begin or end; it is told which ranges no
/// host write is in and no watch lies over.
pub(super) fn settled<R>(f: impl FnOnce(&dyn Fn(u64, u64) -> bool) -> R) -> R {
    settled_but(false, f)
}

/// As [`settled`]. `beside`: a watch may lie there as well, unless its pages
/// are about to go read-only; and none closes or opens any before `f` is done.
pub(super) fn settled_but<R>(beside: bool, f: impl FnOnce(&dyn Fn(u64, u64) -> bool) -> R) -> R {
    install();
    let beside = beside && common();
    // The last one of a watch comes for `PAGES` when it goes: behind them.
    let keep = std::cell::RefCell::new(Vec::new());
    let active = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
    let pages = beside.then(|| PAGES.lock().unwrap_or_else(|e| e.into_inner()));
    let result = f(&|start, end| {
        let mut clear = !active.iter().any(|&(a, b)| a < end && start < b);
        if clear {
            over(start, end, |watch| {
                let soon = !watch.quiet && !watch.armed.load(Acquire) && !watch.dirty();
                clear &= beside && !soon;
                if beside {
                    keep.borrow_mut().push(watch.clone());
                }
            });
        }
        clear
    });
    drop(pages);
    drop(active);
    result
}

pub(crate) fn overlaps_watch(address: u64, size: u64) -> bool {
    if !enabled() || size == 0 {
        return false;
    }
    let Some(end) = address.checked_add(size) else {
        return true;
    };
    let (start, end) = page_range(address, end);
    let mut hit = false;
    over(start, end, |_| hit = true);
    hit
}

/// Whether some watch has pages of this range read-only now.
pub(crate) fn armed_over(address: u64, size: u64) -> bool {
    let Some(end) = address.checked_add(size) else { return false };
    let (start, end) = page_range(address, end);
    let mut hit = false;
    over(start, end, |watch| hit |= watch.armed.load(Relaxed));
    hit
}

impl Watch {
    /// Whether its bytes were written since its last detile.
    pub(crate) fn dirty(&self) -> bool {
        self.writes.load(Acquire) != self.seen.load(Acquire) || self.released.load(Relaxed)
    }

    /// How often its bytes were marked as written, detiled or not.
    pub(crate) fn version(&self) -> u64 {
        self.writes.load(Acquire)
    }

    pub(crate) fn released(&self) -> bool {
        self.released.load(Relaxed)
    }

    pub(crate) fn abandoned(&self) -> bool {
        self.abandoned.load(Relaxed)
    }

    fn gate(&self) -> std::sync::MutexGuard<'_, ()> {
        self.gate.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// `owner` hears of loads into its bytes from now on.
    pub(crate) fn own(&self, owner: impl FnOnce() -> Owner) {
        self.owner.get_or_init(owner);
    }

    fn mark(&self) {
        self.writes.fetch_add(1, AcqRel);
        let _gate = self.gate();
        if self.armed.load(Acquire) {
            self.tell_hot();
        }
        if common() {
            // Not from inside of `over`, which this looks up again.
            let mut keep = Vec::new();
            let pages = PAGES.lock().unwrap_or_else(|e| e.into_inner());
            let open = if self.armed.swap(false, AcqRel) { open_own(self.start, self.end, &mut keep) } else { Vec::new() };
            drop(pages);
            open.into_iter().for_each(|(start, end)| opened_here(start, end));
        } else if self.armed.swap(false, AcqRel) {
            protect(self.start, self.end, PAGE_READWRITE);
            opened_here(self.start, self.end);
        }
    }

    /// Pages in VRAM may hold a part of it (`HOT_BESIDE_TEXTURES`): they go home
    /// before its own pages are closed or opened, for what they open again when
    /// they leave is what was open when they moved.
    fn tell_hot(&self) {
        use super::core_memory::hot;
        if hot::beside_textures_once() {
            hot::shared(self.start, self.end, hot::Cause::Texture);
        }
    }

    /// Armed, and its pages read-only. If they will not take that it is not.
    /// With its gate held.
    fn close(&self) -> bool {
        self.tell_hot();
        let mut keep = Vec::new();
        let pages = common().then(|| PAGES.lock().unwrap_or_else(|e| e.into_inner()));
        self.armed.store(true, Release);
        if protect(self.start, self.end, PAGE_READONLY) {
            return true;
        }
        self.armed.store(false, Release);
        if pages.is_some() {
            // What was tried has opened pages of theirs.
            armed_in(self.start, self.end, &mut keep);
            for watch in keep.iter().filter(|watch| watch.armed.load(Acquire)) {
                watch.writes.fetch_add(1, AcqRel);
            }
        }
        drop(pages);
        false
    }

    /// A detile of its current bytes is recorded: the GPU reads them when it
    /// runs, so a store from now on is a new version. Pages go read-only,
    /// unless a host write is landing in them (then it stays dirty).
    pub(crate) fn detiled(&self) {
        let started = std::time::Instant::now();
        DETILES.fetch_add(1, Relaxed);
        let active = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
        if active.iter().any(|&(start, end)| start < self.end && end > self.start) {
            return;
        }
        if self.released.load(Acquire) {
            self.tell_hot();
            // Remapped or re-protected since: ours again only if all
            // read-write (one query per such detile, not per frame).
            let armable = if crate::live::on(crate::live::Id::FastCoreWatch) {
                may_arm_fast(self.start, self.end).is_ok()
            } else {
                may_arm(self.start, self.end)
            };
            if !armable {
                self.abandoned.store(true, Release);
                return;
            }
            self.released.store(false, Release);
        }
        let writes = self.writes.load(Acquire);
        // A load that begins from here on marks it, and waits at the gate to open it.
        let gate = self.gate();
        let active = (!short()).then_some(active);
        if self.close() {
            self.seen.store(writes, Release);
        } else {
            // Pages that will not take a protection (an imported view, error
            // 87): this texture goes back to the old checks rather than
            // detiling every frame.
            self.abandoned.store(true, Release);
            REFUSED.fetch_add(1, Relaxed);
        }
        drop(gate);
        drop(active);
        if crate::live::on(crate::live::Id::FastCoreWatch)
            && self.phys_epoch.load(Acquire) == super::mapping_epoch()
        {
            PHYS_SKIPPED.fetch_add(1, Relaxed);
        } else {
            refresh_watch_phys(self);
        }
        REARM_NS.fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
    }
}

impl Watch {
    /// As [`detiled`](Self::detiled), and the pages go read-only on a thread of
    /// its own (`ARM_ASIDE`). The card must not run the detile before that:
    /// [`wait_armed`]. What the title stores until then the card still reads.
    pub(crate) fn detiled_aside(self: &Arc<Self>) {
        if !crate::live::on(crate::live::Id::ArmAside) || self.released.load(Acquire) || !arm_thread() {
            return self.detiled();
        }
        {
            let active = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
            if active.iter().any(|&(start, end)| start < self.end && end > self.start) {
                DETILES.fetch_add(1, Relaxed);
                return;
            }
            self.seen.store(self.writes.load(Acquire), Release);
        }
        let mut line = ARMING.lock().unwrap_or_else(|e| e.into_inner());
        line.waiting.push_back(self.clone());
        line.open += 1;
        drop(line);
        ARM_NEWS.notify_one();
    }

    /// Its pages go read-only, unless it was written since.
    fn arm(&self) {
        let started = std::time::Instant::now();
        DETILES.fetch_add(1, Relaxed);
        let active = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
        if self.dirty() || self.released.load(Acquire) || self.abandoned.load(Acquire) {
            return;
        }
        let gate = self.gate();
        let active = (!short()).then_some(active);
        if !self.close() {
            self.abandoned.store(true, Release);
            REFUSED.fetch_add(1, Relaxed);
        }
        drop(gate);
        drop(active);
        if crate::live::on(crate::live::Id::FastCoreWatch)
            && self.phys_epoch.load(Acquire) == super::mapping_epoch()
        {
            PHYS_SKIPPED.fetch_add(1, Relaxed);
        } else {
            refresh_watch_phys(self);
        }
        REARM_NS.fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
    }
}

/// Watches whose pages are to go read-only, and how many of them are not yet,
/// the one in hand included.
struct Arming {
    waiting: std::collections::VecDeque<Arc<Watch>>,
    open: usize,
}

static ARMING: Mutex<Arming> = Mutex::new(Arming { waiting: std::collections::VecDeque::new(), open: 0 });
static ARM_NEWS: std::sync::Condvar = std::sync::Condvar::new();
static ARMED: std::sync::Condvar = std::sync::Condvar::new();

fn arm_thread() -> bool {
    static THERE: OnceLock<bool> = OnceLock::new();
    let run = || {
        loop {
            let next = {
                let mut line = ARMING.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    match line.waiting.pop_front() {
                        Some(next) => break next,
                        None => line = ARM_NEWS.wait(line).unwrap_or_else(|e| e.into_inner()),
                    }
                }
            };
            next.arm();
            drop(next);
            ARMING.lock().unwrap_or_else(|e| e.into_inner()).open -= 1;
            ARMED.notify_all();
        }
    };
    *THERE.get_or_init(|| std::thread::Builder::new().name("oldwolf-arm".to_owned()).spawn(run).is_ok())
}

/// Returns once every watch given to that thread has its pages read-only: in
/// front of each submission.
pub(crate) fn wait_armed() {
    let mut line = ARMING.lock().unwrap_or_else(|e| e.into_inner());
    while line.open != 0 {
        line = ARMED.wait(line).unwrap_or_else(|e| e.into_inner());
    }
}

impl Drop for Watch {
    fn drop(&mut self) {
        if common() {
            if !self.armed.load(Acquire) {
                return;
            }
            self.tell_hot();
            let mut keep = Vec::new();
            let pages = PAGES.lock().unwrap_or_else(|e| e.into_inner());
            let open = open_own(self.start, self.end, &mut keep);
            // Last, for `going`.
            self.armed.store(false, Release);
            drop(pages);
            for (start, end) in open {
                opened_here(start, end);
                super::core_memory::hot::shared(start, end, super::core_memory::hot::Cause::Texture);
            }
            return;
        }
        if self.armed.swap(false, AcqRel) {
            let shared = shared();
            if shared && twin(self.start, self.end) {
                // The pages are the other one's now, and stay read-only.
                return;
            }
            protect(self.start, self.end, PAGE_READWRITE);
            opened_here(self.start, self.end);
            if shared {
                // One that was armed just now has lost its pages' protection.
                over(self.start, self.end, |watch| {
                    if watch.armed.load(Acquire) && (watch.start, watch.end) == (self.start, self.end) {
                        watch.writes.fetch_add(1, AcqRel);
                    }
                });
            }
            // `settled` no longer sees a watch that is on its way out: a page
            // may have moved into VRAM while it was still read-only here.
            super::core_memory::hot::shared(self.start, self.end, super::core_memory::hot::Cause::Texture);
        }
    }
}

/// The host is about to write, is writing, or wrote `address..+size`
/// (`begin`: Some(true) opens a bracket, Some(false) closes it, None: a
/// notice with no bracket). Marks and opens every watch over it first.
pub(crate) fn host_write(address: usize, size: usize, begin: Option<bool>) {
    if size != 0 && (enabled() || super::core_memory::hot::running()) {
        mark_host_write(address, size, begin);
    }
}

fn mark_host_write(address: usize, size: usize, begin: Option<bool>) {
    mark_write(address, size, begin, super::core_memory::hot::Cause::Host);
}

/// The GPU is queued to write `address..+size`. Marks and opens every texture
/// watch and leaves read-only hot copies, while letting card-owned VRAM pages
/// (`HOT_VRAM_OWN`) stay in place.
pub(crate) fn gpu_write(address: usize, size: usize) {
    if size != 0 && (enabled() || super::core_memory::hot::running()) {
        mark_write(address, size, None, super::core_memory::hot::Cause::Card);
    }
}

/// `HOST_WRITE_SHORT`.
fn short() -> bool {
    crate::live::on(crate::live::Id::HostWriteShort)
}

/// [`mark_write`] with `ACTIVE` held only to change it. While the range is
/// in the list no watch over it is armed and no page there moves, so it goes in
/// first and out last.
fn mark_write_short(start: u64, end: u64, begin: Option<bool>, cause: super::core_memory::hot::Cause) {
    let list = || ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
    if begin != Some(false) {
        list().push((start, end));
    }
    mark_over(start, end, begin, cause);
    if begin != Some(true) {
        let mut active = list();
        if let Some(at) = active.iter().position(|&range| range == (start, end)) {
            active.swap_remove(at);
        }
        // For a notice as well: who saw it in the list waits for this.
        ENDED.fetch_add(1, Release);
    }
}

fn mark_write(address: usize, size: usize, begin: Option<bool>, cause: super::core_memory::hot::Cause) {
    let (start, end) = page_range(address as u64, address as u64 + size as u64);
    if short() {
        return mark_write_short(start, end, begin, cause);
    }
    let mut active = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
    match begin {
        Some(true) => active.push((start, end)),
        Some(false) => {
            if let Some(at) = active.iter().position(|&range| range == (start, end)) {
                active.swap_remove(at);
            }
            ENDED.fetch_add(1, Release);
        }
        None => {}
    }
    mark_over(start, end, begin, cause);
}

fn mark_over(start: u64, end: u64, begin: Option<bool>, cause: super::core_memory::hot::Cause) {
    super::core_memory::hot::written(start, end, cause);
    // At the start of a load nothing is there yet.
    let loaded = begin != Some(true) && crate::live::on(crate::live::Id::TextureWritten);
    let mut owners = Vec::new();
    let common = common();
    let mut found = Vec::new();
    over(start, end, |watch| {
        STREAM_MARKS.fetch_add(1, Relaxed);
        if common {
            found.push(watch.clone());
        } else {
            watch.mark();
        }
        if loaded {
            owners.extend(watch.owner.get().cloned());
        }
    });
    // Each leaves the pages it has in common with one whose turn comes later.
    found.iter().for_each(|watch| watch.mark());
    tell(owners);
}

/// Owners hear of mappings and of the title's own stores as well
/// (`TEXTURE_AT_SEGMENT`).
fn tells_all() -> bool {
    crate::live::on(crate::live::Id::TextureWritten) && crate::live::on(crate::live::Id::TextureAtSegment)
}

fn tell(owners: Vec<Owner>) {
    if !owners.is_empty() {
        let mut loaded = LOADED.lock().unwrap_or_else(|e| e.into_inner());
        let room = LOADED_AT_MOST.saturating_sub(loaded.len());
        loaded.extend(owners.into_iter().take(room));
        ANY_LOADED.store(true, Release);
    }
}

/// The title shows other memory at `address..+size` from now on. Whoever keeps
/// its bytes by a revision has to have noticed before this.
pub(crate) fn mapped(address: usize, size: usize) {
    if size == 0 || !enabled() || !tells_all() {
        return;
    }
    let (start, end) = page_range(address as u64, address as u64 + size as u64);
    let mut owners = Vec::new();
    over(start, end, |watch| owners.extend(watch.owner.get().cloned()));
    tell(owners);
}

/// Whether [`take_loaded`] has something.
pub(crate) fn any_loaded() -> bool {
    ANY_LOADED.load(Acquire)
}

/// Whose bytes the host has loaded since the last call.
pub(crate) fn take_loaded() -> Vec<Owner> {
    if !any_loaded() {
        return Vec::new();
    }
    let mut loaded = LOADED.lock().unwrap_or_else(|e| e.into_inner());
    ANY_LOADED.store(false, Release);
    std::mem::take(&mut *loaded)
}

/// Changes whenever something has been loaded.
pub(crate) fn ended() -> u64 {
    ENDED.load(Acquire)
}

/// Whether the list of loads in flight is held right now.
pub(crate) fn loads_taken() -> bool {
    matches!(ACTIVE.try_lock(), Err(std::sync::TryLockError::WouldBlock))
}

/// Whether pages change their protection for a watch right now.
pub(crate) fn pages_taken() -> bool {
    matches!(PAGES.try_lock(), Err(std::sync::TryLockError::WouldBlock))
}

/// Where the host is loading something now, to ask [`landing_in`].
pub(crate) fn active() -> Vec<(u64, u64)> {
    ACTIVE.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

pub(crate) fn landing_in(active: &[(u64, u64)], address: u64, size: u64) -> bool {
    let (start, end) = page_range(address, address.saturating_add(size));
    active.iter().any(|&(a, b)| a < end && start < b)
}

/// Whether the host is still loading something there.
pub(crate) fn landing(address: u64, size: u64) -> bool {
    let (start, end) = page_range(address, address.saturating_add(size));
    ACTIVE.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|&(a, b)| a < end && start < b)
}

/// The title changed the protection of `address..+size`, or the memory is
/// going away: watches over it stop arming (the pages are not ours to
/// protect any more). What else they have read-only goes back to read-write:
/// it stays where it is, and when such a watch goes it opens nothing.
pub(crate) fn unmanaged(address: usize, size: usize) {
    if size == 0 || !enabled() && !super::core_memory::hot::running() {
        return;
    }
    let (start, end) = page_range(address as u64, address as u64 + size as u64);
    let_go(start, end);
}

fn let_go(start: u64, end: u64) {
    let _active = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
    super::core_memory::hot::protected(start, end);
    // Not from inside of `over`, which `open_own` looks up again.
    let mut found = Vec::new();
    over(start, end, |watch| found.push(watch.clone()));
    let common = common();
    for watch in &found {
        let _gate = watch.gate();
        watch.released.store(true, Release);
        // As wherever pages are opened: one the card has in its own memory goes
        // home first, or nobody hears of what is written into it from here on.
        if watch.armed.load(Acquire) {
            watch.tell_hot();
        }
        let mut keep = Vec::new();
        let pages = common.then(|| PAGES.lock().unwrap_or_else(|e| e.into_inner()));
        if !watch.armed.swap(false, AcqRel) {
            continue;
        }
        // One found by its section can lie at other addresses altogether.
        let rest = [(watch.start, watch.end.min(start)), (watch.start.max(end), watch.end)];
        for (from, to) in rest.into_iter().filter(|(from, to)| from < to) {
            if common {
                open_own(from, to, &mut keep);
            } else {
                protect(from, to, PAGE_READWRITE);
            }
        }
        drop(pages);
        rest.into_iter().filter(|(from, to)| from < to).for_each(|(from, to)| opened_here(from, to));
    }
}

/// First store into an armed texture's pages: mark it, pages read-write.
unsafe extern "system" fn fault(info: *mut EXCEPTION_POINTERS) -> i32 {
    const CONTINUE_EXECUTION: i32 = -1;
    const CONTINUE_SEARCH: i32 = 0;
    // SAFETY: the system passes a valid record.
    let record = unsafe { &*(*info).ExceptionRecord };
    if record.ExceptionCode != EXCEPTION_ACCESS_VIOLATION || record.NumberParameters < 2 || record.ExceptionInformation[0] > 1 {
        return CONTINUE_SEARCH;
    }
    let address = record.ExceptionInformation[1] as u64;
    super::core_memory::hot::own::note_code(
        address as usize,
        record.ExceptionAddress as usize,
        record.ExceptionInformation[0] == 1,
    );
    if record.ExceptionInformation[0] == 0 {
        // Only pages the card owns cannot be read.
        return if super::core_memory::hot::own::read_fault(address as usize) { CONTINUE_EXECUTION } else { CONTINUE_SEARCH };
    }
    if super::core_memory::hot::fault(address as usize) {
        return CONTINUE_EXECUTION;
    }
    let mut ours = false;
    let tells_all = tells_all();
    let mut owners = Vec::new();
    let common = common();
    let mut found = Vec::new();
    // One found by its section alone opens its own addresses and not this one.
    let mut here = false;
    over(address, address + 1, |watch| {
        here |= !watch.quiet && (watch.start..watch.end).contains(&address);
        watch.writes.fetch_add(1, AcqRel);
        if tells_all {
            owners.extend(watch.owner.get().cloned());
        }
        if watch.quiet {
            return;
        }
        ours = true;
        if common {
            found.push(watch.clone());
            return;
        }
        watch.armed.store(false, Release);
        // Unconditionally: another watch over the same page may have armed it.
        protect(watch.start, watch.end, PAGE_READWRITE);
        opened_here(watch.start, watch.end);
    });
    if ours && common {
        found.iter().for_each(|watch| watch.tell_hot());
        let mut keep = Vec::new();
        let pages = PAGES.lock().unwrap_or_else(|e| e.into_inner());
        found.iter().for_each(|watch| watch.armed.store(false, Release));
        // Unconditionally, as above. One armed since holds the page: the store
        // comes here again.
        let open: Vec<_> = found.iter().flat_map(|watch| open_own(watch.start, watch.end, &mut keep)).collect();
        drop(pages);
        open.into_iter().for_each(|(start, end)| opened_here(start, end));
    } else if !ours && common && again(address) {
        std::thread::yield_now();
        return CONTINUE_EXECUTION;
    }
    tell(owners);
    if ours && !here && !again(address) {
        // Read-only for nobody here: tried again it would come back for ever.
        FAULTS.fetch_add(1, Relaxed);
        return CONTINUE_SEARCH;
    }
    if ours {
        FAULTS.fetch_add(1, Relaxed);
        CONTINUE_EXECUTION
    } else {
        CONTINUE_SEARCH
    }
}

/// `faults stream_marks detiles rearm_ms refused` so far, for the timing line.
pub(crate) fn stats() -> (u64, u64, u64, f64, u64) {
    (FAULTS.load(Relaxed), STREAM_MARKS.load(Relaxed), DETILES.load(Relaxed), REARM_NS.load(Relaxed) as f64 / 1e6, REFUSED.load(Relaxed))
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, VirtualAlloc, VirtualFree};

    /// For tests that count faults, or cause some, or change how watches share.
    pub(in crate::guest) static ALONE: Mutex<()> = Mutex::new(());

    /// Watch logic only (no GPU): first detile arms, a CPU store faults once
    /// and marks, a host write marks and opens, an active host write keeps
    /// the pages open.
    #[test]
    fn core_texture_watch_marks_writes() {
        let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
        const SIZE: usize = 64 << 10;
        // SAFETY: plain committed read-write memory owned by the test.
        let base = unsafe { VirtualAlloc(std::ptr::null(), SIZE, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) } as u64;
        assert_ne!(base, 0);
        let watch = watch(base + 0x1000, 0x8000).expect("read-write pages");
        assert!(watch.dirty(), "dirty until the first detile");
        watch.detiled();
        assert!(!watch.dirty());
        let faults = FAULTS.load(Relaxed);
        // SAFETY: the test's own memory; the store faults once and is let through.
        unsafe { (base as *mut u8).add(0x2000).write_volatile(7) };
        unsafe { (base as *mut u8).add(0x3000).write_volatile(8) };
        assert_eq!(FAULTS.load(Relaxed), faults + 1, "one fault per rewrite");
        assert!(watch.dirty());
        assert_eq!(unsafe { (base as *const u8).add(0x2000).read_volatile() }, 7);
        watch.detiled();
        assert!(!watch.dirty());
        // A store outside the watch's pages does not mark it.
        unsafe { (base as *mut u8).add(0xc000).write_volatile(1) };
        assert!(!watch.dirty());
        // Host write bracket: marks, opens, and blocks re-arming until it ends.
        let faults = FAULTS.load(Relaxed);
        mark_host_write(base as usize + 0x4000, 0x100, Some(true));
        assert!(watch.dirty());
        watch.detiled();
        assert!(watch.dirty(), "not re-armed while a host write is landing");
        unsafe { (base as *mut u8).add(0x4000).write_volatile(9) };
        assert_eq!(FAULTS.load(Relaxed), faults, "opened before the host write");
        mark_host_write(base as usize + 0x4000, 0x100, Some(false));
        watch.detiled();
        assert!(!watch.dirty());
        drop(watch);
        // Dropped: pages read-write again, no fault counted.
        let faults = FAULTS.load(Relaxed);
        unsafe { (base as *mut u8).add(0x2000).write_volatile(1) };
        assert_eq!(FAULTS.load(Relaxed), faults);
        // SAFETY: our own allocation.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    fn is_read_only(at: u64) -> bool {
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: plain query.
        assert_ne!(unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) }, 0);
        assert!(info.Protect == PAGE_READONLY || info.Protect == PAGE_READWRITE, "{:#x}", info.Protect);
        info.Protect == PAGE_READONLY
    }

    /// The title maps another page over the end of a texture (or changes its
    /// protection). What of the texture lies before and behind that is nobody's
    /// then, and must take a store after the texture is gone (0.1.4: a file was
    /// unpacked into such a page).
    #[test]
    fn core_texture_watch_leaves_no_page_read_only_beside_a_remapping() {
        let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
        const SIZE: usize = 256 << 10;
        for mode in [0, 2] {
            crate::live::set_for_test(crate::live::Id::WatchShared, mode);
            // SAFETY: plain committed read-write memory owned by the test.
            let base = unsafe { VirtualAlloc(std::ptr::null(), SIZE, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) } as u64;
            assert_ne!(base, 0);
            // The last small page of one 64 KiB page, all of the next one, the first of a third.
            let one = watch(base + 0xf000, 0x1_2000).expect("read-write pages");
            one.detiled();
            assert!(is_read_only(base + 0xf000) && is_read_only(base + 0x2_0000));
            let_go(base + 0x1_0000, base + 0x2_0000);
            assert!(one.dirty() && one.released());
            assert!(!is_read_only(base + 0xf000), "mode {mode}: before what went");
            assert!(!is_read_only(base + 0x2_0000), "mode {mode}: behind what went");
            assert!(is_read_only(base + 0x1_0000), "what the title changes itself is left to it");
            drop(one);
            // SAFETY: the test's own memory.
            unsafe { (base as *mut u8).add(0xf000).write_volatile(7) };

            if mode == 2 {
                // Another texture that needs the page keeps it, and hears of a store.
                let other = watch(base + 0x3_0000, 0x1000).expect("read-write pages");
                other.detiled();
                let two = watch(base + 0x3_0000, 0x2000).expect("one page of it is the other one's");
                two.detiled();
                let_go(base + 0x3_1000, base + 0x3_2000);
                drop(two);
                assert!(is_read_only(base + 0x3_0000) && !other.dirty());
                // SAFETY: as above; the store faults once and is let through.
                unsafe { (base as *mut u8).add(0x3_0000).write_volatile(7) };
                assert!(other.dirty());
            }
            // SAFETY: our own allocation.
            unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
        }
        crate::live::set_for_test(crate::live::Id::WatchShared, 0);
    }

    /// A store into a read-only page that no watch lies over, though one lies
    /// over the same memory at another address: that one hears of it, and the
    /// store is not sent back to the page for ever.
    #[test]
    fn core_texture_watch_of_another_address_does_not_hold_a_store() {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_RECORD;
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile};
        let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
        const SIZE: usize = 64 << 10;
        const SECTION: u64 = 0x7e57_0239;
        // SAFETY: a section and two views of the test's own.
        let (section, one, two) = unsafe {
            let section = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE, 0, SIZE as u32, std::ptr::null());
            assert!(!section.is_null());
            (section, MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, SIZE), MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, SIZE))
        };
        let (a, b) = (one.Value as u64, two.Value as u64);
        assert!(a != 0 && b != 0);
        for at in [a, b] {
            crate::guest::mapped::map(at as usize, at as usize + SIZE, SECTION, 0);
        }
        let store = |at: u64| {
            // SAFETY: zeroed is a valid record.
            let mut record: EXCEPTION_RECORD = unsafe { std::mem::zeroed() };
            record.ExceptionCode = EXCEPTION_ACCESS_VIOLATION;
            record.NumberParameters = 2;
            (record.ExceptionInformation[0], record.ExceptionInformation[1]) = (1, at as usize);
            let mut info = EXCEPTION_POINTERS { ExceptionRecord: &mut record, ContextRecord: std::ptr::null_mut() };
            // SAFETY: what the system would pass.
            unsafe { fault(&mut info) }
        };
        for mode in [0, 2] {
            crate::live::set_for_test(crate::live::Id::WatchShared, mode);
            let watch = watch(a + 0x4000, 0x2000).expect("read-write pages");
            watch.detiled();
            // Its own page: heard and opened.
            assert_eq!(store(a + 0x4000), -1);
            assert!(watch.dirty() && !is_read_only(a + 0x4000));
            watch.detiled();
            assert!(!watch.dirty());
            // The same bytes at the other address, read-only for nobody.
            assert!(protect(b + 0x4000, b + 0x5000, PAGE_READONLY));
            assert_eq!(store(b + 0x4000), 0, "mode {mode}: who comes behind decides");
            assert!(watch.dirty(), "mode {mode}: it heard of the store");
            assert!(protect(b + 0x4000, b + 0x5000, PAGE_READWRITE));
            // Opened by another thread meanwhile: the store is made again.
            assert_eq!(store(b + 0x4000), -1);
        }
        crate::live::set_for_test(crate::live::Id::WatchShared, 0);
        for (at, view) in [(a, one), (b, two)] {
            crate::guest::mapped::unmap(at as usize);
            // SAFETY: our own view.
            unsafe { UnmapViewOfFile(view) };
        }
        // SAFETY: our own section.
        unsafe { CloseHandle(section) };
    }

    /// Some of a texture's pages are gone when it lets go of the rest.
    #[test]
    fn core_texture_watch_opens_what_lies_behind_a_hole() {
        let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
        const SIZE: usize = 64 << 10;
        // SAFETY: plain committed read-write memory owned by the test.
        let base = unsafe { VirtualAlloc(std::ptr::null(), SIZE, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) } as u64;
        assert_ne!(base, 0);
        let watch = watch(base, 0x8000).expect("read-write pages");
        watch.detiled();
        // SAFETY: one page of our own goes, and nobody is told.
        assert_ne!(unsafe { VirtualFree((base + 0x3000) as *mut _, 0x1000, windows_sys::Win32::System::Memory::MEM_DECOMMIT) }, 0);
        mark_host_write(base as usize, 0x8000, None);
        assert!(!is_read_only(base) && !is_read_only(base + 0x2000));
        assert!(!is_read_only(base + 0x4000) && !is_read_only(base + 0x7000), "behind the hole");
        drop(watch);
        // SAFETY: our own allocation.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    /// `ARM_ASIDE`: clean at once, read-only when the wait is over, and what is
    /// written in between makes it dirty.
    #[test]
    fn core_texture_watch_armed_aside() {
        let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
        const SIZE: usize = 64 << 10;
        // SAFETY: plain committed read-write memory owned by the test.
        let base = unsafe { VirtualAlloc(std::ptr::null(), SIZE, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) } as u64;
        assert_ne!(base, 0);
        crate::live::set_for_test(crate::live::Id::ArmAside, 1);
        let watch = watch(base + 0x1000, 0x8000).expect("read-write pages");
        watch.detiled_aside();
        wait_armed();
        assert!(!watch.dirty());
        // SAFETY: the test's own memory; the store faults once and is let through.
        unsafe { (base as *mut u8).add(0x2000).write_volatile(7) };
        assert!(watch.dirty(), "its pages were read-only");
        for _ in 0..50 {
            watch.detiled_aside();
            assert!(!watch.dirty());
            mark_host_write(base as usize + 0x4000, 0x100, None);
            wait_armed();
            assert!(watch.dirty(), "written before or after its pages went read-only");
        }
        mark_host_write(base as usize + 0x4000, 0x100, Some(true));
        watch.detiled_aside();
        assert!(watch.dirty(), "a host write is landing");
        mark_host_write(base as usize + 0x4000, 0x100, Some(false));
        crate::live::set_for_test(crate::live::Id::ArmAside, 0);
        drop(watch);
        // SAFETY: our own allocation.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    /// Who only listens can do so where another texture has the pages read-only,
    /// hears of every write a watch hears of, and leaves the pages alone.
    #[test]
    fn core_texture_listener_beside_a_watch() {
        let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
        const SIZE: usize = 64 << 10;
        // SAFETY: plain committed read-write memory owned by the test.
        let base = unsafe { VirtualAlloc(std::ptr::null(), SIZE, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) } as u64;
        assert_ne!(base, 0);
        let whole = watch(base, 0x8000).expect("read-write pages");
        whole.detiled();
        assert!(!whole.dirty() && armed_over(base + 0x7fff, 1) && !armed_over(base + 0x8000, 1));
        assert!(watch(base, 0x1000).is_none(), "no second watch over read-only pages");
        crate::live::set_for_test(crate::live::Id::WatchShared, 1);
        assert!(watch(base, 0x1000).is_none(), "nor beside one over other pages");
        crate::live::set_for_test(crate::live::Id::WatchShared, 0);
        let small = listen(base, 0x1000).expect("they can be read");
        let heard = small.version();
        let faults = FAULTS.load(Relaxed);
        // SAFETY: the test's own memory; the store faults once and is let through.
        unsafe { (base as *mut u8).add(0x10).write_volatile(7) };
        assert_eq!(FAULTS.load(Relaxed), faults + 1);
        assert!(whole.dirty() && small.version() == heard + 1, "both hear of it");
        whole.detiled();
        unsafe { (base as *mut u8).add(0x4000).write_volatile(7) };
        assert!(whole.dirty() && small.version() == heard + 1, "not its bytes");
        mark_host_write(base as usize, 0x100, None);
        assert_eq!(small.version(), heard + 2);
        drop(small);
        whole.detiled();
        assert!(armed_over(base, 0x8000), "it took nothing away");
        drop(whole);
        // SAFETY: our own allocation.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    /// `WATCH_SHARED`: two textures at one address. A store marks both, and the
    /// one that stays hears of stores after the other has gone.
    #[test]
    fn core_texture_two_watches_share_their_pages() {
        let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
        crate::live::set_for_test(crate::live::Id::WatchShared, 1);
        const SIZE: usize = 64 << 10;
        // SAFETY: plain committed read-write memory owned by the test.
        let base = unsafe { VirtualAlloc(std::ptr::null(), SIZE, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) } as u64;
        assert_ne!(base, 0);
        // SAFETY (all of them): the test's own memory; a watched store faults once.
        let store = |at: usize| unsafe { (base as *mut u8).add(at).write_volatile(7) };
        let old = watch(base, 0x8000).expect("read-write pages");
        old.detiled();
        let new = watch(base, 0x8000).expect("beside its twin");
        assert!(new.dirty() && !old.dirty());
        new.detiled();
        store(0x10);
        assert!(old.dirty() && new.dirty(), "both hear of it");
        old.detiled();
        new.detiled();
        drop(old);
        assert!(!new.dirty() && armed_over(base, 0x8000));
        store(0x4000);
        assert!(new.dirty(), "the pages were still read-only");
        // The old one goes while the new one has nothing armed: they are open.
        let last = watch(base, 0x8000).expect("read-write pages");
        last.detiled();
        drop(last);
        assert!(all_read_write(base, base + 0x8000), "nobody is left to open them");
        // Two threads: whatever is stored after a detile is heard of.
        for round in 0..300 {
            let old = watch(base, 0x8000).expect("a watch");
            old.detiled();
            let next = watch(base, 0x8000).expect("beside its twin");
            std::thread::scope(|s| {
                s.spawn(|| next.detiled());
                s.spawn(move || drop(old));
            });
            let clean = !next.dirty();
            store(0x100 + round);
            assert!(!clean || next.dirty(), "round {round}: a store nobody heard of");
        }
        drop(new);
        assert!(all_read_write(base, base + 0x8000));
        crate::live::set_for_test(crate::live::Id::WatchShared, 0);
        // SAFETY: our own allocation.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn core_texture_pages_outside_of_ranges() {
        assert_eq!(outside(2, 9, &[]), [(2, 9)]);
        assert_eq!(outside(2, 9, &[(2, 9)]), []);
        assert_eq!(outside(2, 9, &[(3, 5), (4, 4), (4, 6), (8, 9)]), [(2, 3), (6, 8)]);
    }

    /// `WATCH_SHARED=2`: watches with one page in common. Each hears of every
    /// store into its own pages, whatever becomes of the other.
    #[test]
    fn core_texture_watches_have_a_page_in_common() {
        let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
        crate::live::set_for_test(crate::live::Id::WatchShared, 2);
        const SIZE: usize = 64 << 10;
        // SAFETY: plain committed read-write memory owned by the test.
        let base = unsafe { VirtualAlloc(std::ptr::null(), SIZE, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) } as u64;
        assert_ne!(base, 0);
        // SAFETY (all of them): the test's own memory; a watched store faults once.
        let store = |at: usize| unsafe { (base as *mut u8).add(at).write_volatile(7) };
        let left = watch(base, 0x2100).expect("read-write pages");
        left.detiled();
        let right = watch(base + 0x2100, 0x2f00).expect("one page in common");
        right.detiled();
        assert!(!left.dirty() && !right.dirty());
        store(0x10);
        assert!(left.dirty() && !right.dirty());
        assert!(all_read_write(base, base + 0x2000) && !all_read_write(base + 0x2000, base + 0x3000), "still the other's");
        store(0x2010);
        assert!(right.dirty(), "heard of in the common page after the other one opened its own");
        // Loads: all of the pages can be written by the kernel, no more is open.
        left.detiled();
        right.detiled();
        mark_host_write(base as usize, 0x100, None);
        assert!(left.dirty() && all_read_write(base, base + 0x2000) && armed_over(base + 0x2000, 1));
        left.detiled();
        mark_host_write(base as usize + 0x2000, 0x100, None);
        assert!(left.dirty() && right.dirty() && all_read_write(base, base + 0x5000));
        // One goes, the other one's pages stay read-only.
        left.detiled();
        right.detiled();
        drop(left);
        assert!(!right.dirty() && all_read_write(base, base + 0x2000));
        store(0x2010);
        assert!(right.dirty());
        // Pages that are read-only for nobody here are left alone.
        right.detiled();
        assert!(protect(base + 0x6000, base + 0x7000, PAGE_READONLY));
        assert!(watch(base + 0x4000, 0x3000).is_none());
        assert!(protect(base + 0x6000, base + 0x7000, PAGE_READWRITE));
        assert!(watch(base + 0x4000, 0x3000).is_some());
        drop(right);
        assert!(all_read_write(base, base + SIZE as u64));
        // Stores, loads, copies and textures that come and go, all at once.
        let stop = AtomicBool::new(false);
        std::thread::scope(|s| {
            s.spawn(|| {
                for round in 0..2000usize {
                    store(0x1000 * (round % 7) + 0x800);
                    if round % 5 == 0 {
                        mark_host_write(base as usize + 0x1000 * (round % 6), 0x1800, Some(true));
                        mark_host_write(base as usize + 0x1000 * (round % 6), 0x1800, Some(false));
                    }
                }
                stop.store(true, Release);
            });
            for lane in 0..2u64 {
                let stop = &stop;
                s.spawn(move || {
                    let mut round = lane;
                    while !stop.load(Acquire) {
                        round += 1;
                        if let Some(watch) = watch(base + 0x800 * (round % 9), 0x1800) {
                            watch.detiled();
                            std::thread::yield_now();
                            watch.detiled();
                        }
                    }
                });
            }
        });
        assert!(all_read_write(base, base + SIZE as u64), "nobody is left to open them");
        // Whatever is stored after a copy is heard of, while the neighbour goes.
        for round in 0..300 {
            let left = watch(base, 0x2100).expect("a watch");
            left.detiled();
            let right = watch(base + 0x2100, 0x1000).expect("one page in common");
            std::thread::scope(|s| {
                s.spawn(|| right.detiled());
                s.spawn(move || drop(left));
            });
            let clean = !right.dirty();
            store(0x2200 + round);
            assert!(!clean || right.dirty(), "round {round}: a store nobody heard of");
        }
        crate::live::set_for_test(crate::live::Id::WatchShared, 0);
        COMMON.store(false, Release);
        // SAFETY: our own allocation.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    /// `WATCH_TAKES`: a texture gets the pages that the watch over copied bytes
    /// holds read-only, who copied them looks again, and a store after either
    /// one's turn is heard of by both.
    #[test]
    fn core_texture_takes_pages_from_the_older_watch() {
        use crate::copy_backing::write_watch::{RangeStamp, any_protected, enabled, register_private};
        let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
        if !enabled() {
            return;
        }
        const SIZE: usize = 64 << 10;
        // SAFETY: plain committed read-write memory owned by the test.
        let base = unsafe { VirtualAlloc(std::ptr::null(), SIZE, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) } as u64;
        assert_ne!(base, 0);
        register_private(base as usize, SIZE);
        // SAFETY (all of them): the test's own memory; a watched store faults once.
        let store = |at: usize| unsafe { (base as *mut u8).add(at).write_volatile(7) };
        let old = RangeStamp::capture(base, 0x8000).expect("tracked");
        assert!(any_protected(base, base + 0x8000) && !old.changed());
        assert!(watch(base, 0x8000).is_none(), "off: refused as before");
        crate::live::set_for_test(crate::live::Id::WatchTakes, 1);
        let new = watch(base, 0x8000).expect("taken over");
        assert!(old.changed() && !any_protected(base, base + 0x8000));
        new.detiled();
        assert!(!new.dirty());
        // One that copies them now finds them read-only for the other.
        let beside = RangeStamp::capture(base, 0x8000).expect("tracked");
        assert!(!beside.changed());
        store(0x2010);
        assert!(new.dirty() && beside.changed(), "both hear of a store");
        // The older one locks them while the texture's are open, then both do.
        let again = RangeStamp::capture(base, 0x8000).expect("tracked");
        new.detiled();
        assert!(!new.dirty() && !again.changed());
        store(0x3010);
        assert!(again.changed() && new.dirty(), "whoever of the two gets the fault");
        drop(new);
        assert!(all_read_write(base, base + 0x2000) || any_protected(base, base + 0x2000));
        crate::live::set_for_test(crate::live::Id::WatchTakes, 0);
        // SAFETY: our own allocation; the watch lets go of it first.
        crate::copy_backing::write_watch::freeing(base as usize, SIZE);
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    /// The owner of a watch hears of a load when it is through, and of nothing
    /// that is not over its bytes.
    #[test]
    fn core_texture_owner_hears_of_loads() {
        const SIZE: usize = 64 << 10;
        // SAFETY: plain committed read-write memory owned by the test.
        let base = unsafe { VirtualAlloc(std::ptr::null(), SIZE, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) } as u64;
        assert_ne!(base, 0);
        crate::live::set_for_test(crate::live::Id::TextureWritten, 1);
        let me: Arc<dyn std::any::Any + Send + Sync> = Arc::new(5u32);
        let watch = listen(base, 0x2000).expect("they can be read");
        watch.own(|| Arc::downgrade(&me));
        // Other tests load as well.
        let mine = || {
            let all = take_loaded();
            all.iter().filter_map(Weak::upgrade).filter(|owner| Arc::ptr_eq(owner, &me)).count()
        };
        mine();
        mark_host_write(base as usize + 0x4000, 0x100, None);
        assert_eq!(mine(), 0, "beside it");
        mark_host_write(base as usize + 0x1000, 0x100, Some(true));
        assert_eq!(mine(), 0, "it has only begun");
        assert!(landing(base, 0x2000) && !landing(base + 0x4000, 0x1000));
        let (now, before) = (active(), ended());
        assert!(landing_in(&now, base, 0x2000) && !landing_in(&now, base + 0x4000, 0x1000));
        mark_host_write(base as usize + 0x1000, 0x100, Some(false));
        assert!(!landing(base, 0x2000));
        assert!(!landing_in(&active(), base, 0x2000) && ended() != before);
        assert_eq!(mine(), 1, "through");
        assert_eq!(mine(), 0, "told once");
        drop(watch);

        // The title's own stores and mappings, with `TEXTURE_AT_SEGMENT`.
        let watch = super::watch(base, 0x2000).expect("read-write pages");
        watch.own(|| Arc::downgrade(&me));
        for all in [false, true] {
            crate::live::set_for_test(crate::live::Id::TextureAtSegment, i64::from(all));
            watch.detiled();
            // SAFETY: the test's own memory; the store faults once and is let through.
            unsafe { (base as *mut u8).add(0x10).write_volatile(7) };
            assert!(watch.dirty());
            assert_eq!(mine(), usize::from(all), "a store");
            unsafe { (base as *mut u8).add(0x1010).write_volatile(7) };
            assert_eq!(mine(), 0, "the first tells of all until the next copy");
        }
        crate::live::set_for_test(crate::live::Id::TextureAtSegment, 0);
        crate::live::set_for_test(crate::live::Id::TextureWritten, 0);
        drop(watch);
        // SAFETY: our own allocation.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    /// `TEXTURE_OWN_WRITES`: a write beside a texture moves the publication of
    /// the page around it, and neither its watch nor that of the mappings. Its
    /// own bytes move the watch.
    #[test]
    fn core_texture_writes_beside_it_are_not_its_own() {
        const SIZE: usize = 192 << 10;
        // SAFETY: plain committed read-write memory owned by the test.
        let all = unsafe { VirtualAlloc(std::ptr::null(), SIZE, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) } as u64;
        assert_ne!(all, 0);
        let base = all.next_multiple_of(64 << 10);
        let watch = super::watch(base + 0x4000, 0x2000).expect("read-write pages");
        let around = super::super::watch_publication(base + 0x4000, 0x2000).unwrap();
        let mapped = super::super::watch_mapping_publication(base + 0x4000, 0x2000).unwrap();
        watch.detiled();
        // Both of what a write of the host does; the second one looks first
        // whether core memory is on.
        super::super::host_write_observed(base as usize + 0x8000, 0x1000);
        super::mark_host_write(base as usize + 0x8000, 0x1000, None);
        assert!(around.load(Relaxed) != 0 && mapped.load(Relaxed) == 0 && !watch.dirty());
        super::super::host_write_observed(base as usize + 0x5000, 0x100);
        super::mark_host_write(base as usize + 0x5000, 0x100, None);
        assert!(mapped.load(Relaxed) == 0 && watch.dirty());
        drop(watch);
        // SAFETY: our own allocation.
        unsafe { VirtualFree(all as *mut _, 0, MEM_RELEASE) };
    }

    /// The watch arms on a title-style view of a pagefile section (how core
    /// textures live), and a protect the OS refuses abandons the watch instead
    /// of leaving it dirty forever.
    #[test]
    fn core_texture_watch_on_section_view_and_refused_protect() {
        let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
        use windows_sys::Win32::{
            Foundation::{CloseHandle, INVALID_HANDLE_VALUE},
            System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MEM_DECOMMIT, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, SEC_COMMIT, UnmapViewOfFile},
        };
        const SIZE: usize = 1 << 20;
        // SAFETY: a test-owned committed section and one view of it.
        let (handle, view) = unsafe {
            let handle = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE | SEC_COMMIT, 0, SIZE as u32, std::ptr::null());
            assert!(!handle.is_null());
            let view = MapViewOfFile(handle, FILE_MAP_WRITE, 0, 0, SIZE);
            assert!(!view.Value.is_null());
            (handle, view.Value as u64)
        };
        let watch = watch(view + 0x1_0000, 0x4_0000).expect("section view is read-write");
        let refused = REFUSED.load(Relaxed);
        watch.detiled();
        assert!(!watch.dirty(), "armed on the section view");
        assert_eq!(REFUSED.load(Relaxed), refused);
        let faults = FAULTS.load(Relaxed);
        // SAFETY: the test's own view.
        unsafe { (view as *mut u8).add(0x2_0000).write_volatile(5) };
        assert_eq!(FAULTS.load(Relaxed), faults + 1);
        assert!(watch.dirty());
        drop(watch);

        // Refused protect: pages gone between watch and detile.
        // SAFETY: plain test memory.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 0x10000, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) } as u64;
        let gone = watch_for_test(base, 0x8000);
        unsafe { VirtualFree(base as *mut _, 0x10000, MEM_DECOMMIT) };
        gone.detiled();
        assert!(gone.abandoned.load(Relaxed), "refused protect abandons");
        assert_eq!(REFUSED.load(Relaxed), refused + 1);
        drop(gone);
        // SAFETY: our own resources.
        unsafe {
            VirtualFree(base as *mut _, 0, MEM_RELEASE);
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: view as *mut _ });
            CloseHandle(handle);
        }
    }

    /// A texture across two adjacent views (two 64 KiB page runs, as the
    /// title maps them) arms: one protect per view, not one refused call.
    #[test]
    fn core_texture_watch_across_two_views_arms() {
        let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
        use windows_sys::Win32::{
            Foundation::{CloseHandle, INVALID_HANDLE_VALUE},
            System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, MapViewOfFileEx, SEC_COMMIT, UnmapViewOfFile},
        };
        const PIECE: usize = 0x1_0000;
        // SAFETY: a test-owned section, two views of it side by side.
        let (handle, base) = unsafe {
            let handle = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE | SEC_COMMIT, 0, (2 * PIECE) as u32, std::ptr::null());
            assert!(!handle.is_null());
            let probe = MapViewOfFile(handle, FILE_MAP_WRITE, 0, 0, 2 * PIECE);
            assert!(!probe.Value.is_null());
            UnmapViewOfFile(probe);
            let base = probe.Value as u64;
            let low = MapViewOfFileEx(handle, FILE_MAP_WRITE, 0, PIECE as u32, PIECE, base as *const _);
            let high = MapViewOfFileEx(handle, FILE_MAP_WRITE, 0, 0, PIECE, (base + PIECE as u64) as *const _);
            assert!(!low.Value.is_null() && !high.Value.is_null(), "adjacent views");
            (handle, base)
        };
        // The cause: one VirtualProtect over both views is refused.
        let mut old: PAGE_PROTECTION_FLAGS = 0;
        // SAFETY: the test's own views; read-write to read-write.
        let one_call = unsafe { VirtualProtect((base + 0x8000) as *const _, PIECE, PAGE_READWRITE, &mut old) };
        assert_eq!(one_call, 0, "one call across two views is refused");
        let watch = watch(base + 0x8000, PIECE as u64).expect("two read-write views");
        let refused = REFUSED.load(Relaxed);
        watch.detiled();
        assert_eq!(REFUSED.load(Relaxed), refused, "not refused across views");
        assert!(!watch.dirty(), "armed on both views");
        let faults = FAULTS.load(Relaxed);
        // SAFETY: the test's own second view.
        unsafe { (base as *mut u8).add(PIECE + 0x2000).write_volatile(3) };
        assert_eq!(FAULTS.load(Relaxed), faults + 1);
        assert!(watch.dirty());
        watch.detiled();
        drop(watch);
        let faults = FAULTS.load(Relaxed);
        // SAFETY: as above; dropped watch left both views read-write.
        unsafe { (base as *mut u8).add(0x9000).write_volatile(4) };
        assert_eq!(FAULTS.load(Relaxed), faults);
        // SAFETY: our own resources.
        unsafe {
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: base as *mut _ });
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: (base + PIECE as u64) as *mut _ });
            CloseHandle(handle);
        }
    }

    /// Watches come, move, are made again and go: the table says the same of
    /// the living ones whichever way it is kept. Prints what one costs.
    #[test]
    fn core_texture_index_kept_equals_the_walked_one() {
        for blocks in 0..2 {
            crate::live::set_for_test(crate::live::Id::WatchByBlock, blocks);
            index_kept_equals_the_walked_one();
        }
        crate::live::set_for_test(crate::live::Id::WatchByBlock, 0);
    }

    /// The tests of the watches once more, by blocks.
    #[test]
    fn core_texture_watches_by_blocks() {
        crate::live::set_for_test(crate::live::Id::WatchByBlock, 1);
        core_texture_two_watches_share_their_pages();
        core_texture_takes_pages_from_the_older_watch();
        core_texture_owner_hears_of_loads();
        core_texture_writes_beside_it_are_not_its_own();
        core_texture_watch_on_section_view_and_refused_protect();
        core_texture_watch_across_two_views_arms();
        core_texture_short_host_writes();
        crate::live::set_for_test(crate::live::Id::WatchByBlock, 0);
    }

    fn index_kept_equals_the_walked_one() {
        const WATCHES: usize = 3000;
        let made = |at: u64| Arc::new(Watch {
            start: at, end: at + PAGE, writes: AtomicU64::new(1), seen: AtomicU64::new(0), armed: AtomicBool::new(false), gate: Mutex::new(()),
            released: AtomicBool::new(false), abandoned: AtomicBool::new(false), quiet: false, owner: OnceLock::new(), listed: Mutex::default(),
            phys_epoch: AtomicU64::new(u64::MAX),
        });
        let mut x = 0x2545_f491_4f6c_dd1du64;
        let mut next = |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % n
        };
        let living = |table: &RwLock<Watches<Watch>>| -> Vec<_> {
            table.read().unwrap().all().into_iter().filter(|(.., w)| w.strong_count() != 0)
                .map(|((g, s, _), e, w)| (g, s, e, w.upgrade().unwrap().start)).collect()
        };
        let place = |at: u64| (0..8).map(|k| (1 + at % 3, (at * 8 + k) << 16, (at * 8 + k + 1) << 16)).collect::<Vec<_>>();
        let tables = [RwLock::new(Watches::new()), RwLock::new(Watches::new())];
        let clean = [AtomicUsize::new(0), AtomicUsize::new(0)];
        let mut time = [std::time::Duration::ZERO; 2];
        // The same steps on two sets of watches, one for each table.
        let mut sets: Vec<([Arc<Watch>; 2], u64)> = Vec::new();
        const AGAIN: usize = 2000;
        for step in 0..WATCHES + AGAIN {
            let at = if step < WATCHES {
                sets.push(([made(step as u64), made(step as u64)], step as u64));
                step
            } else {
                let at = next(WATCHES as u64) as usize;
                match next(10) {
                    0 => sets[at] = ([made(step as u64), made(step as u64)], next(1 << 20)),
                    1 => sets[at].1 = next(1 << 20),
                    _ => {}
                }
                at
            };
            let (pair, spot) = &sets[at];
            for keep in [0, 1] {
                let begun = std::time::Instant::now();
                list_phys(&tables[keep], &clean[keep], &pair[keep], place(*spot), keep == 1);
                if step >= WATCHES {
                    time[keep] += begun.elapsed();
                }
            }
            if step % 500 == 499 {
                let (mut walked, mut kept) = (living(&tables[0]), living(&tables[1]));
                walked.sort_unstable();
                kept.sort_unstable();
                assert_eq!(walked, kept, "step {step}");
            }
        }
        let len = tables[1].read().unwrap().len();
        assert!(len <= 2 * 8 * WATCHES + 1024, "{len} entries");
        println!("one texture made again among {WATCHES}: walked {:.1} us, kept {:.2} us",
            time[0].as_secs_f64() * 1e6 / AGAIN as f64, time[1].as_secs_f64() * 1e6 / AGAIN as f64);
    }

    /// Loads that write through the kernel (which cannot fault its way into a
    /// read-only page) against detiles of two textures that share a page: no
    /// load fails, and what was loaded last is always seen as new.
    #[test]
    fn core_texture_short_host_writes() {
        use windows_sys::Win32::System::{Diagnostics::Debug::ReadProcessMemory, Threading::GetCurrentProcess};
        let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
        crate::live::set_for_test(crate::live::Id::HostWriteShort, 1);
        const SIZE: usize = 256 << 10;
        // SAFETY: plain committed read-write memory owned by the test.
        let base = unsafe { VirtualAlloc(std::ptr::null(), SIZE, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) } as usize;
        let textures = [watch_for_test(base as u64 + 0x1000, 0x1f800), watch_for_test(base as u64 + 0x20800, 0x18000)];
        let stop = AtomicBool::new(false);
        let armed = AtomicUsize::new(0);
        std::thread::scope(|s| {
            let loads: Vec<_> = (0..4usize).map(|n| {
                let textures = &textures;
                s.spawn(move || {
                    let from = [n as u8 + 1; 0x3000];
                    for turn in 0..4000usize {
                        // Two loaders each share their pages.
                        let at = base + 0x1000 + (n / 2) * 0x1f000 + (turn % 3) * 0x800;
                        mark_host_write(at, from.len(), Some(true));
                        let mut done = 0;
                        // SAFETY: both ranges belong to the test.
                        let ok = unsafe { ReadProcessMemory(GetCurrentProcess(), from.as_ptr().cast(), at as *mut _, from.len(), &mut done) };
                        assert!(ok != 0 && done == from.len(), "load {n} turn {turn}: a page was read-only");
                        let before: Vec<u64> = textures.iter().map(|t| t.version()).collect();
                        mark_host_write(at, from.len(), Some(false));
                        let hit = n / 2;
                        assert!(textures[hit].version() > before[hit], "the end of a load marks");
                    }
                })
            }).collect();
            s.spawn(|| {
                while !stop.load(Relaxed) {
                    for texture in &textures {
                        if texture.dirty() {
                            texture.detiled();
                            armed.fetch_add(usize::from(!texture.dirty()), Relaxed);
                        }
                    }
                }
            });
            let failed = loads.into_iter().map(|l| l.join()).filter(Result::is_err).count();
            stop.store(true, Relaxed);
            assert_eq!(failed, 0);
        });
        assert!(armed.load(Relaxed) > 0, "never armed: nothing was tested");
        assert!(ACTIVE.lock().unwrap_or_else(|e| e.into_inner()).is_empty(), "no load is left in the list");
        for texture in &textures {
            texture.detiled();
            assert!(!texture.dirty());
        }
        // A notice without a bracket marks and leaves nothing behind.
        mark_host_write(base + 0x2000, 0x100, None);
        assert!(textures[0].dirty() && !textures[1].dirty());
        assert!(ACTIVE.lock().unwrap_or_else(|e| e.into_inner()).is_empty());
        crate::live::set_for_test(crate::live::Id::HostWriteShort, 0);
        drop(textures);
        // SAFETY: the test's own allocation.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn gpu_write_marks_texture_watches_and_leaves_active_clean() {
        let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
        crate::live::set_for_test(crate::live::Id::HostWriteShort, 1);
        const SIZE: usize = 128 << 10;
        // SAFETY: plain committed read-write memory owned by the test.
        let base = unsafe { VirtualAlloc(std::ptr::null(), SIZE, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) } as usize;
        let t0 = watch_for_test(base as u64 + 0x1000, 0x8000);
        let t1 = watch_for_test(base as u64 + 0x10000, 0x8000);
        t0.detiled();
        t1.detiled();
        assert!(!t0.dirty() && !t1.dirty());
        mark_write(base + 0x2000, 0x1000, None, crate::guest::core_memory::hot::Cause::Card);
        assert!(t0.dirty(), "gpu write must still dirty overlapping texture watch");
        assert!(!t1.dirty(), "non-overlapping texture watch stays clean");
        assert!(ACTIVE.lock().unwrap_or_else(|e| e.into_inner()).is_empty());
        crate::live::set_for_test(crate::live::Id::HostWriteShort, 0);
        drop((t0, t1));
        // SAFETY: the test's own allocation.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn fast_core_watch_skips_phys_reindex_until_mapping_epoch_changes() {
        let _alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
        crate::live::set_for_test(crate::live::Id::FastCoreWatch, 1);
        const SIZE: usize = 64 << 10;
        // SAFETY: plain committed read-write memory owned by the test.
        let base = unsafe { VirtualAlloc(std::ptr::null(), SIZE, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) } as u64;
        assert_ne!(base, 0);
        let w = watch_for_test(base + 0x1000, 0x8000);
        assert_eq!(w.phys_epoch.load(Acquire), crate::guest::mapping_epoch());
        let before = PHYS_SKIPPED.load(Relaxed);
        w.detiled();
        assert_eq!(PHYS_SKIPPED.load(Relaxed), before + 1, "unchanged epoch skips phys reindex");
        // Advancing the mapping epoch forces refresh_watch_phys on the next detile.
        crate::guest::advance_test_epoch();
        let after_epoch = crate::guest::mapping_epoch();
        w.detiled();
        assert_eq!(PHYS_SKIPPED.load(Relaxed), before + 1, "changed epoch must refresh phys index");
        assert_eq!(w.phys_epoch.load(Acquire), after_epoch);
        // Subsequent detile at the new epoch skips again.
        w.detiled();
        assert_eq!(PHYS_SKIPPED.load(Relaxed), before + 2);
        crate::live::set_for_test(crate::live::Id::FastCoreWatch, 0);
        drop(w);
        // SAFETY: the test's own allocation.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    fn watch_for_test(base: u64, size: u64) -> Arc<Watch> {
        watch(base, size).expect("read-write pages")
    }
}
