//! Title memory held in VRAM (`HOT_VRAM`).
//!
//! The title's memory is system RAM here, so every read of a shader crosses
//! PCIe: 4 M vertices of 16 bytes take 6.3 ms there and 0.5 ms in VRAM. The
//! console has one fast memory. So the 64 KiB pages that the card reads frame
//! after frame and nobody writes are copied into VRAM once, and the region's
//! sparse buffer shows the copy at the same address: no shader changes.
//!
//! A page stays a copy only as long as nobody writes its home:
//! - the CPU: the page is read-only, its first write faults ([`fault`]);
//! - the kernel and the runtime: they tell first ([`written`]);
//! - the card: a segment says what it writes before its submit ([`used`]);
//! - a second view of the same memory, or a remap: the table says
//!   ([`count`], [`moved`]).
//!
//! Then it leaves ([`leave`]): writable again at once, and its home is bound
//! back before the next submit ([`take`]).
//!
//! What the card itself writes can live in VRAM too (`HOT_VRAM_OWN`): then the
//! copy is the truth, see [`own`].
//!
//! Locks: `ACTIVE` (textures), then `TABLE`, then a region's `current`; `HOT`
//! before `TABLE`. [`leave`] takes none: it runs inside the fault handler and
//! under the table's write lock.

use std::{
    collections::{BTreeMap, HashMap, HashSet, VecDeque},
    sync::{
        Arc, Mutex, MutexGuard,
        atomic::{AtomicBool, AtomicPtr, AtomicU8, AtomicU16, AtomicU32, AtomicU64, AtomicUsize, Ordering::*, fence},
    },
    time::{Duration, Instant},
};

use ash::vk::{self, Handle};
use windows_sys::Win32::System::{
    Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, VirtualProtect,
        VirtualQuery,
    },
    Threading::{WaitOnAddress, WakeByAddressAll},
};

/// Wakes every thread parked in [`wait_state`] on `state`.
/// Must be called after the `SeqCst` atomic store/RMW that clears `OWN`,
/// `OPENING`, or `GUARDING`.
#[inline]
pub(super) fn wake_state(state: &AtomicU16) {
    // SAFETY: `state` is a live `AtomicU16` (2-byte address-wait target).
    unsafe { WakeByAddressAll((state as *const AtomicU16).cast()) };
}

/// Spins briefly (`spins` iterations) for `state` to change from `observed`,
/// then parks in the kernel via `WaitOnAddress` (up to `timeout_ms` ms).
#[inline]
pub(super) fn wait_state(state: &AtomicU16, observed: u16, spins: u32, timeout_ms: u32) {
    for _ in 0..spins {
        std::hint::spin_loop();
        if state.load(SeqCst) != observed {
            return;
        }
    }
    let compare = observed;
    // SAFETY: `state` and `compare` are valid 2-byte aligned `u16` values.
    // `WaitOnAddress` atomically compares `*state == compare` under the kernel
    // address-wait bucket lock before parking.
    unsafe {
        WaitOnAddress(
            (state as *const AtomicU16).cast(),
            (&raw const compare).cast(),
            size_of::<u16>(),
            timeout_ms,
        );
    }
}

use super::{Bind, Buffer, Gpu, Region, SPARSE_PAGE as PAGE, Section, TABLE, Table, View};

#[path = "core_own.rs"]
pub(crate) mod own;

use own::OWN;

const BLOCK_PAGES: usize = 1024;
const BLOCK_BYTES: u64 = (BLOCK_PAGES * PAGE) as u64;
/// Free VRAM that always stays: below it a block goes back.
const KEEP: u64 = crate::copy_backing::VRAM_FLOOR;
/// Blocks of their own, and behind them those in holes between the textures.
const WHOLE_BLOCKS: usize = 16;
const MAX_BLOCKS: usize = WHOLE_BLOCKS + 32;
/// A smaller hole is not worth a block.
const LEAST_HOLE: u64 = 1 << 20;
const SLOTS: usize = MAX_BLOCKS * BLOCK_PAGES;
/// Frames in one period: a page is wanted when two periods in a row read it.
const PERIOD: u32 = 2;
/// With `HOT_VRAM_SAMPLE` reads are followed in one period of so many, and
/// that one stands for all of them.
const SAMPLED: u32 = 4;
/// Frames nobody may have written a page before it moves.
const QUIET: u32 = 12;
/// Frames between the two looks that must show the same bytes.
const GAP: u32 = 4;
/// Periods without a read after which a page makes room for others.
const COLD: u32 = 64;
/// Pages in one copy (16 MiB: about 2 ms of the card's time).
const FLIGHT: usize = 256;
/// Pages the worker reads in one round.
const LOOKS: usize = 512;
const CHECKS: usize = 24;
const BACK: usize = 32;
/// A read range over this is not followed page by page.
const MAX_READ: u64 = 16 << 20;
/// With `HOT_VRAM_BIG` those up to this size are, once a period: the title
/// keeps whole kinds of geometry in pools of 24 to 50 MiB, each under one
/// descriptor.
const MAX_POOL: u64 = 64 << 20;
/// What the card writes it writes again: such a page stays home this much
/// longer.
const CARD_QUIET: u32 = 120;
/// A buffer of one model or less, for [`Page::near`].
const NEAR: u64 = 1 << 20;
/// A write range over this many pages is kept as a range.
const WIDE_PAGES: usize = 4096;

fn lock<T>(what: &Mutex<T>) -> MutexGuard<'_, T> {
    what.lock().unwrap_or_else(|p| p.into_inner())
}

// ---------------------------------------------------------------- pages

const OURS: u16 = 1;
/// Read-only by us.
const ARMED: u16 = 2;
/// Its home is written or gone: to be bound back.
const LEAVING: u16 = 4;
/// A thread is making it writable.
const OPENING: u16 = 8;
/// Bound back while a thread was still making it writable.
const HOME: u16 = 16;
/// The card finds the copy here (another address of it may show the home).
const BOUND: u16 = 32;
/// `arm` is making it read-only.
const GUARDING: u16 = 64;
/// The title itself has it read-only: never to be opened by us.
const KEPT: u16 = 128;

/// So many addresses may show one page.
const FACES: usize = 16;
/// The same for a copy that is only read, as long as `HOT_VRAM_OWN` is off.
const FEW_FACES: usize = 4;

/// All zero: never read, nobody's.
struct Page {
    state: AtomicU16,
    /// How often it came back soon: it waits twice as long each time.
    back: AtomicU8,
    /// Why it was refused last (`No` + 1), for the report.
    why: AtomicU8,
    /// Who wrote it last (`Cause` + 1), for the report.
    by: AtomicU8,
    /// Which of its 4 KiB were read-only for somebody else when it moved
    /// (`HOT_BESIDE_TEXTURES`), one bit each: not ours to open.
    closed: AtomicU16,
    /// Its slot in VRAM + 1.
    slot: AtomicU32,
    /// The last period that read it.
    read: AtomicU32,
    /// The last period in which a range of at most [`NEAR`] did: what a wide
    /// one names is mostly not read. For the report.
    near: AtomicU32,
    /// The last frame that wrote it.
    written: AtomicU32,
    /// Not before this frame again.
    cool: AtomicU32,
    /// The frame it moved in.
    since: AtomicU32,
    /// The id + 1 of the next address that shows the same memory: a ring.
    next: AtomicU32,
    /// Not the card's own before this frame, and how often the CPU came.
    rest: AtomicU32,
    tries: AtomicU8,
    /// How often the CPU fetched it out of VRAM: it rests twice as long each time
    /// (`HOT_REST_GROWS`).
    fetched: AtomicU8,
    /// The frame the CPU came for it when it was the card's own.
    late: AtomicU32,
    /// Why it is not the card's own, for the report ([`own::reason`]).
    not_own: AtomicU8,
}

impl Page {
    /// Many segments of a frame write the same pages. One that is noted
    /// already is only looked at, so that the recorders do not take its line
    /// from each other; behind the fence who arms the page sees it as well.
    fn wrote(&self, now: u32, cause: Cause) {
        if self.written.load(Relaxed) < now {
            self.written.fetch_max(now, Relaxed);
        }
        let by = cause as u8 + 1;
        if self.by.load(Relaxed) != by {
            self.by.store(by, Relaxed);
        }
    }
}

/// The pages of one region. Never freed: the fault handler may be in it.
pub(super) struct Area {
    number: u32,
    base: usize,
    end: usize,
    open: AtomicBool,
    ours: AtomicU32,
    copies: AtomicU32,
    pages: &'static [Page],
}

/// A region has up to 256 GiB.
const INDEX_BITS: u32 = 22;
const MAX_AREAS: usize = 1000;
/// So many there were before. Each region the card touches takes a place, the
/// smallest too, and what comes after the last place is followed by nobody.
/// The later ones count only with `HOT_VRAM_BIG`.
const FIRST_AREAS: u32 = 60;
static AREAS: [AtomicPtr<Area>; MAX_AREAS] = [const { AtomicPtr::new(std::ptr::null_mut()) }; MAX_AREAS];
static AREA_COUNT: AtomicUsize = AtomicUsize::new(0);
/// Regions that found no place.
static AREAS_FULL: AtomicU64 = AtomicU64::new(0);

/// For each 2 MiB of the first 256 GiB: the number + 1 of the area there, or
/// `MANY`: look through all of them.
const CHUNK_SHIFT: u32 = 21;
const CHUNKS: usize = 1 << (38 - CHUNK_SHIFT);
const MANY: u16 = u16::MAX;
static CHUNK_AREA: [AtomicU16; CHUNKS] = [const { AtomicU16::new(0) }; CHUNKS];

fn chunk_area(address: usize) -> u16 {
    CHUNK_AREA.get(address >> CHUNK_SHIFT).map_or(MANY, |c| c.load(SeqCst))
}

fn chunks_of(base: usize, end: usize) -> &'static [AtomicU16] {
    let last = ((end - 1) >> CHUNK_SHIFT).min(CHUNKS - 1);
    CHUNK_AREA.get(base >> CHUNK_SHIFT..=last).unwrap_or(&[])
}
static OURS_ALL: AtomicU32 = AtomicU32::new(0);

fn area(number: usize) -> Option<&'static Area> {
    // SAFETY: areas are leaked, and stored whole.
    unsafe { AREAS.get(number)?.load(Acquire).as_ref() }
}

fn areas() -> impl Iterator<Item = &'static Area> {
    (0..AREA_COUNT.load(Acquire)).filter_map(area).filter(|a| a.open.load(Acquire))
}

fn area_at(address: usize) -> Option<&'static Area> {
    match chunk_area(address) {
        0 => None,
        MANY => areas().find(|a| a.base <= address && address < a.end),
        n => area(n as usize - 1).filter(|a| a.open.load(Acquire) && a.base <= address && address < a.end),
    }
}

fn classify_page_state(state: u16) -> &'static str {
    if state & BOUND != 0 {
        if state & OWN != 0 { "own" } else { "hot" }
    } else if state & (OURS | OWN | LEAVING | OPENING | GUARDING) != 0 {
        "moving"
    } else {
        "sys"
    }
}

/// Lock-free read-only home of the 64 KiB page containing `address` for frame dumps.
pub(crate) fn page_home(address: u64) -> &'static str {
    let addr = address as usize;
    let Some(area) = area_at(addr) else {
        return "sys";
    };
    let index = (addr - area.base) / PAGE;
    let Some(page) = area.pages.get(index) else {
        return "sys";
    };
    classify_page_state(page.state.load(Relaxed))
}

/// The areas with pages of `start..end`: seldom more than one.
fn areas_in(start: usize, end: usize) -> impl Iterator<Item = &'static Area> {
    let one = area_at(start).filter(|a| end <= a.end);
    let few = end > start && (end - start) >> CHUNK_SHIFT < 16;
    let none = one.is_none()
        && few
        && (start >> CHUNK_SHIFT..=(end - 1) >> CHUNK_SHIFT).all(|c| chunk_area(c << CHUNK_SHIFT) == 0);
    let all = (one.is_none() && !none).then(areas).into_iter().flatten();
    one.into_iter().chain(all.filter(move |a| a.base < end && start < a.end))
}

impl Area {
    fn id(&self, index: usize) -> u32 {
        self.number << INDEX_BITS | index as u32
    }

    fn start(&self, index: usize) -> usize {
        self.base + index * PAGE
    }

    /// The pages of `start..end` that lie in here.
    fn pages_of(&self, start: usize, end: usize) -> std::ops::Range<usize> {
        let (start, end) = (start.max(self.base), end.min(self.end));
        if start >= end {
            return 0..0;
        }
        (start - self.base) / PAGE..(end - self.base).div_ceil(PAGE)
    }
}

fn page_of(id: u32) -> Option<(&'static Area, usize)> {
    let area = area((id >> INDEX_BITS) as usize)?;
    let index = (id & ((1 << INDEX_BITS) - 1)) as usize;
    (index < area.pages.len()).then_some((area, index))
}

/// A region the card starts to use.
fn open(base: usize, end: usize) -> Option<u32> {
    static ONE: Mutex<()> = Mutex::new(());
    let _one = lock(&ONE);
    let used = AREA_COUNT.load(Acquire);
    let free = |&i: &usize| {
        area(i).is_none_or(|a| !a.open.load(SeqCst) && a.ours.load(SeqCst) == 0 && a.copies.load(SeqCst) == 0)
    };
    let Some(at) = (0..used).find(free).or((used < MAX_AREAS).then_some(used)) else {
        AREAS_FULL.fetch_add(1, Relaxed);
        return None;
    };
    let count = (end - base) / PAGE;
    if count == 0 || count >= 1 << INDEX_BITS {
        return None;
    }
    let layout = std::alloc::Layout::array::<Page>(count).ok()?;
    // SAFETY: a zeroed `Page` is a valid one; never freed.
    let pages = unsafe {
        let raw = std::alloc::alloc_zeroed(layout) as *const Page;
        if raw.is_null() {
            return None;
        }
        std::slice::from_raw_parts(raw, count)
    };
    let new = Area {
        number: at as u32,
        base,
        end,
        open: AtomicBool::new(true),
        ours: AtomicU32::new(0),
        copies: AtomicU32::new(0),
        pages,
    };
    AREAS[at].store(Box::into_raw(Box::new(new)), Release);
    AREA_COUNT.store(used.max(at + 1), Release);
    for chunk in chunks_of(base, end) {
        let to = at as u16 + 1;
        if chunk.compare_exchange(0, to, SeqCst, SeqCst).is_err_and(|was| was != to) {
            chunk.store(MANY, SeqCst);
        }
    }
    Some(at as u32)
}

/// The area of a region, made when it has none.
pub(super) fn area_of(region: &Region) -> Option<&'static Area> {
    if region.area.get().is_none()
        && let Some(new) = open(region.base, region.end)
        && region.area.set(new).is_err()
    {
        close(new);
    }
    area(*region.area.get()? as usize)
}

/// The title frees the region.
pub(super) fn close(number: u32) {
    let Some(area) = area(number as usize) else { return };
    area.open.store(false, SeqCst);
    // A chunk that more than one had stays `MANY`: slower, not wrong.
    for chunk in chunks_of(area.base, area.end) {
        let _ = chunk.compare_exchange(number as u16 + 1, 0, SeqCst, SeqCst);
    }
    if area.ours.load(SeqCst) != 0 {
        for index in 0..area.pages.len() {
            leave_but(area, index, Cause::Remap, area.base..area.end);
        }
    }
}

// ---------------------------------------------------------------- views

/// One page of a section: how many views show it, where (address / PAGE),
/// and the id + 1 of a page that is a copy of it.
#[derive(Default)]
pub(super) struct Shown {
    views: AtomicU32,
    hot: AtomicU32,
    /// An address the title took it from shows it still (`released`): its id.
    pub(super) kept: AtomicU32,
    at: [AtomicU32; FACES],
}

pub(super) fn shown(size: u64) -> Box<[Shown]> {
    (0..size.div_ceil(PAGE as u64)).map(|_| Shown::default()).collect()
}

impl Shown {
    pub(super) fn has_views(&self) -> bool {
        self.views.load(SeqCst) != 0
    }

    /// All addresses that show it; `None`: more than we keep.
    fn addresses(&self) -> Option<Vec<usize>> {
        let list: Vec<_> = self.at.iter().map(|a| a.load(SeqCst) as usize * PAGE).filter(|&a| a != 0).collect();
        (list.len() == self.views.load(SeqCst) as usize).then_some(list)
    }
}

/// A view of these bytes of a section comes or goes at `address` (table
/// write lock held). A copy is written through any of its addresses, so one
/// made without this view goes home.
pub(super) fn count(shown: &[Shown], address: usize, offset: u64, bytes: usize, add: bool) {
    let last = ((offset + bytes as u64).div_ceil(PAGE as u64) as usize).min(shown.len());
    let first = ((offset / PAGE as u64) as usize).min(last);
    for (i, page) in shown[first..last].iter().enumerate() {
        let at = (address.wrapping_sub(offset as usize).wrapping_add((first + i) * PAGE) / PAGE) as u32;
        let (from, to) = if add { (0, at) } else { (at, 0) };
        let _ = page.at.iter().any(|a| a.compare_exchange(from, to, SeqCst, SeqCst).is_ok());
        if !add {
            let _ = page.views.fetch_update(SeqCst, SeqCst, |n| n.checked_sub(1));
            continue;
        }
        let more = page.views.fetch_add(1, SeqCst) != 0;
        super::released::wanted(page);
        if more
            && let Some(id) = page.hot.load(SeqCst).checked_sub(1)
            && let Some((area, index)) = page_of(id)
        {
            leave(area, index, Cause::Alias);
        }
    }
}

/// These addresses show something else from now on.
pub(super) fn moved(start: usize, end: usize, open: bool) {
    if OURS_ALL.load(SeqCst) == 0 {
        return;
    }
    for area in areas_in(start, end).filter(|a| a.ours.load(SeqCst) != 0) {
        for index in area.pages_of(start, end) {
            leave_but(area, index, Cause::Remap, if open { 0..0 } else { start..end });
        }
    }
}

/// The title changed the protection of these pages itself: not ours to undo.
pub(crate) fn protected(start: u64, end: u64) {
    moved(start as usize, end as usize, false);
}

// ---------------------------------------------------------------- leaving

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Cause {
    Cpu,
    Host,
    Card,
    Alias,
    Remap,
    Texture,
    Check,
    Room,
    Cold,
    Off,
}
const CAUSES: [&str; 10] = ["cpu", "host", "card", "alias", "remap", "texture", "check", "room", "cold", "off"];
static LEFT: [AtomicU64; CAUSES.len()] = [const { AtomicU64::new(0) }; CAUSES.len()];
/// Pages told of as written, by who.
static WROTE: [AtomicU64; CAUSES.len()] = [const { AtomicU64::new(0) }; CAUSES.len()];

/// A slot to bind back, one bit each.
static LEAVERS: [AtomicU64; SLOTS / 64] = [const { AtomicU64::new(0) }; SLOTS / 64];
static RETURNS: AtomicBool = AtomicBool::new(false);

/// Every thread that needs the page back says so itself: the one that was
/// first may not have come this far when this one submits.
fn tell(page: &Page) {
    if let Some(slot) = page.slot.load(SeqCst).checked_sub(1) {
        LEAVERS[slot as usize / 64].fetch_or(1 << (slot % 64), SeqCst);
    }
    RETURNS.store(true, SeqCst);
}

fn protect(address: usize, to: u32) -> Option<u32> {
    let mut was = 0;
    // SAFETY: changes the protection of title pages only; fails on others.
    (unsafe { VirtualProtect(address as *const _, PAGE, to, &mut was) } != 0).then_some(was)
}

/// Its parts of 4 KiB that are read-only, if all of them are plain memory of one
/// view that can be read. All of them: the title has it so itself.
fn closed_parts(start: usize) -> Option<u16> {
    const PART: usize = 4096;
    let (mut closed, mut at, mut whole) = (0u16, start, 0);
    while at < start + PAGE {
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: a query, whatever is there.
        let got = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
        if got == 0 || info.State != MEM_COMMIT || (at != start && info.AllocationBase as usize != whole) {
            return None;
        }
        whole = info.AllocationBase as usize;
        let end = (info.BaseAddress as usize + info.RegionSize).min(start + PAGE);
        match info.Protect {
            PAGE_READWRITE => {}
            PAGE_READONLY => (at..end).step_by(PART).for_each(|p| closed |= 1 << ((p - start) / PART)),
            _ => return None,
        }
        at = end;
    }
    Some(closed)
}

/// Writable again, but for what was not when it moved.
fn open_page(start: usize, page: &Page) {
    let closed = page.closed.load(SeqCst);
    if closed == 0 {
        protect(start, PAGE_READWRITE);
        return;
    }
    let mut at = 0;
    while at < 16 {
        let run = (!closed >> at).trailing_ones().min(16 - at);
        if run == 0 {
            at += 1;
            continue;
        }
        let mut old = 0;
        // SAFETY: as `protect`, a part of that page.
        unsafe { VirtualProtect((start + at as usize * 4096) as *const _, run as usize * 4096, PAGE_READWRITE, &mut old) };
        at += run;
    }
}

/// `HOT_BESIDE_TEXTURES`, which needs to be told of what others open and close.
pub(crate) fn beside_textures() -> bool {
    crate::live::on(crate::live::Id::HotBesideTextures) && crate::live::on(crate::live::Id::HotVramTold)
}

/// It was on once: switched off, the pages it brought are still there for a
/// moment, and have to hear of what a texture opens and closes.
static BESIDE_ONCE: AtomicBool = AtomicBool::new(false);

pub(crate) fn beside_textures_once() -> bool {
    BESIDE_ONCE.load(SeqCst)
}

fn gone(area: &Area) {
    area.ours.fetch_sub(1, SeqCst);
    OURS_ALL.fetch_sub(1, SeqCst);
}

/// The page, and the other addresses of the same copy. No locks.
fn group(area: &'static Area, index: usize) -> ([(&'static Area, usize); FACES], usize) {
    let mut list = [(area, index); FACES];
    let mut n = 1;
    let mut next = area.pages[index].next.load(SeqCst);
    while n < FACES
        && let Some(id) = next.checked_sub(1)
        && id != area.id(index)
        && let Some((area, index)) = page_of(id)
    {
        list[n] = (area, index);
        n += 1;
        next = area.pages[index].next.load(SeqCst);
    }
    (list, n)
}

fn leave(area: &'static Area, index: usize, cause: Cause) -> bool {
    leave_but(area, index, cause, 0..0)
}

/// The page's home counts again, at all its addresses: from now on the CPU
/// can write them (but `closed`, which the title is changing itself), and
/// the next submit binds them back. No locks. `true` when this call did it.
fn leave_but(area: &'static Area, index: usize, cause: Cause, closed: std::ops::Range<usize>) -> bool {
    if area.pages[index].state.load(SeqCst) & OWN != 0 {
        return own::leave(area, index, cause);
    }
    let (pages, n) = group(area, index);
    let pages = &pages[..n];
    // All of them first, then the opening: who writes through one address
    // must not find another one still taken for a good copy.
    let mut opens = [false; FACES];
    let mut did = false;
    for (i, &(area, index)) in pages.iter().enumerate() {
        let page = &area.pages[index];
        let open = !closed.contains(&area.start(index));
        let opening = |s: u16| open && s & ARMED != 0 && s & KEPT == 0;
        match page.state.fetch_update(SeqCst, SeqCst, |s| {
            (s & OURS != 0 && s & (LEAVING | OWN) == 0)
                .then(|| s & !ARMED | LEAVING | if opening(s) { OPENING } else { 0 })
        }) {
            Ok(was) => {
                opens[i] = opening(was);
                did |= i == 0;
                tell(page);
            }
            // Made the card's own since we looked above.
            Err(now) if now & OWN != 0 => {
                own::leave(area, index, cause);
            }
            Err(now) if now & OURS != 0 => tell(page),
            Err(_) => {}
        }
    }
    if did {
        let now = now();
        let wrote = matches!(cause, Cause::Cpu | Cause::Host | Cause::Card | Cause::Check);
        if wrote {
            area.pages[index].written.fetch_max(now, Relaxed);
        }
        for &(area, index) in pages {
            let page = &area.pages[index];
            if wrote {
                let soon = now.wrapping_sub(page.since.load(Relaxed)) <= 600;
                let back = if soon { page.back.load(Relaxed).min(10) } else { 0 };
                page.cool.store(now + (16 << back), Relaxed);
                page.back.store(back + 1, Relaxed);
            } else {
                page.cool.store(now + 8, Relaxed);
            }
        }
        LEFT[cause as usize].fetch_add(1, Relaxed);
    }
    for (&(area, index), _) in pages.iter().zip(opens).filter(|(_, open)| *open) {
        open_page(area.start(index), &area.pages[index]);
        let was = area.pages[index]
            .state
            .fetch_update(SeqCst, SeqCst, |s| Some(if s & HOME != 0 { 0 } else { s & !OPENING }))
            .unwrap_or(0);
        wake_state(&area.pages[index].state);
        if was & HOME != 0 {
            gone(area);
        }
    }
    did
}

/// The page shows its home again (or never showed the copy): nobody's.
fn settle(area: &Area, index: usize) {
    let page = &area.pages[index];
    page.slot.store(0, SeqCst);
    page.next.store(0, SeqCst);
    let was = page
        .state
        .fetch_update(SeqCst, SeqCst, |s| Some(if s & OPENING != 0 { s | HOME } else { 0 }))
        .unwrap_or(0);
    if was & OPENING == 0 {
        wake_state(&page.state);
        gone(area);
    }
}

fn is_writable(address: usize) -> bool {
    let mut info = MEMORY_BASIC_INFORMATION::default();
    // SAFETY: a query, whatever is there.
    let got = unsafe { VirtualQuery(address as *const _, &mut info, size_of_val(&info)) };
    got != 0 && info.State == MEM_COMMIT && info.Protect & 0xff == PAGE_READWRITE
}

/// A CPU write to this read-only page will go through: it is ours.
pub(crate) fn opens(address: usize) -> bool {
    running()
        && (area_at(address).is_some_and(|a| a.pages[(address - a.base) / PAGE].state.load(SeqCst) & OURS != 0)
            || is_writable(address))
}

/// A write of the CPU faulted here. `true`: it can go on.
pub(crate) fn fault(address: usize) -> bool {
    if OURS_ALL.load(SeqCst) == 0 && !running() {
        return false;
    }
    let Some(area) = area_at(address) else { return false };
    let index = (address - area.base) / PAGE;
    let page = &area.pages[index];
    page.written.fetch_max(now(), Relaxed);
    page.by.store(Cause::Cpu as u8 + 1, Relaxed);
    loop {
        let state = page.state.load(SeqCst);
        if state & OWN != 0 {
            own::touch(area, index, Cause::Cpu);
            if BROKEN.load(SeqCst) {
                return is_writable(address);
            }
        } else if state & (OPENING | GUARDING) != 0 {
            wait_state(&page.state, state, 32, 5);
        } else if state & ARMED != 0 {
            leave(area, index, Cause::Cpu);
        } else {
            // Another thread's write opened it, or it is not one of ours.
            return is_writable(address);
        }
    }
}

/// Ranges too wide to mark page by page, with their last frame.
static WIDE: Mutex<Vec<(usize, usize, u32)>> = Mutex::new(Vec::new());

/// `start..end` is written, or is about to be, by the card or the kernel.
pub(crate) fn written(start: u64, end: u64, cause: Cause) {
    if !running() {
        return;
    }
    let now = now() + if cause == Cause::Card { CARD_QUIET } else { 0 };
    for area in areas_in(start as usize, end as usize) {
        let pages = area.pages_of(start as usize, end as usize);
        if pages.is_empty() {
            continue;
        }
        WROTE[cause as usize].fetch_add(pages.len() as u64, Relaxed);
        if pages.len() > WIDE_PAGES {
            let mut wide = lock(&WIDE);
            match wide.iter_mut().find(|w| (w.0, w.1) == (start as usize, end as usize)) {
                Some(w) => w.2 = w.2.max(now),
                None => wide.push((start as usize, end as usize, now)),
            }
        } else {
            for page in &area.pages[pages.clone()] {
                page.wrote(now, cause);
            }
        }
        // With the fence in `arm`: it sees this write, or we see its page.
        fence(SeqCst);
        if area.ours.load(SeqCst) == 0 {
            continue;
        }
        for index in pages {
            let page = &area.pages[index];
            let state = page.state.load(SeqCst);
            if state & OWN != 0 {
                // It may write what is its own.
                if cause != Cause::Card {
                    own::touch(area, index, cause);
                }
            } else if state & OURS != 0 {
                leave(area, index, cause);
                // The kernel cannot write a page that is still read-only.
                loop {
                    let s = page.state.load(SeqCst);
                    if s & (OPENING | GUARDING) == 0 {
                        break;
                    }
                    wait_state(&page.state, s, 32, 5);
                }
            }
        }
    }
}

/// Two others make title pages read-only and writable again: the watch over
/// copied bytes (`copy_backing::write_watch`) and a texture's
/// (`core_textures::Watch`). [`arm`] asks for no live texture watch, but not
/// for the first, and a texture watch on its way out cannot be asked for. Its
/// pages are read-only then, are taken for the title's own ([`KEPT`]), and
/// the other one opens them without a word: the first write of the CPU after
/// that is seen by nobody. So the others say it here (`HOT_VRAM_TOLD`): before
/// they open pages, and before they close them. No locks for up to
/// `WIDE_PAGES`, for one of them says it from the fault handler.
pub(crate) fn shared(start: u64, end: u64, cause: Cause) {
    if crate::live::on(crate::live::Id::HotVramTold) {
        written(start, end, cause);
    }
}

/// Title memory under the descriptors a shader could write through, and how
/// many of them name it. Half of the compute programs that store take their
/// descriptors from the whole heap by an index of their own: which one they
/// write is known to nobody before they run.
/// In parts, for every recorder comes by with every such slot it changes.
static WRITABLE: [Mutex<BTreeMap<(u64, u64), u32>>; 32] = [const { Mutex::new(BTreeMap::new()) }; 32];

fn writable_part((start, end): (u64, u64)) -> &'static Mutex<BTreeMap<(u64, u64), u32>> {
    let hash = (start ^ end.rotate_left(32)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    &WRITABLE[(hash >> 59) as usize]
}

/// A descriptor to write `address..+bytes` comes or goes.
pub(crate) fn writable(address: u64, bytes: u64, add: bool) {
    let key = (address, address.saturating_add(bytes));
    let changed = {
        let mut all = lock(writable_part(key));
        let count = all.entry(key).or_default();
        *count = if add { *count + 1 } else { count.saturating_sub(1) };
        let now = *count;
        if now == 0 {
            all.remove(&key);
        }
        now == u32::from(add)
    };
    // Work on the queue may still write through one that is gone.
    if changed {
        written(key.0, key.1, Cause::Card);
    }
}

/// All of it, in order and without overlaps.
fn writable_spans() -> Vec<(u64, u64)> {
    // All parts at one moment: a slot that goes from one range to another is
    // in the new one's part before it leaves the old one's.
    let parts = WRITABLE.each_ref().map(lock);
    let mut all: Vec<(u64, u64)> = parts.iter().flat_map(|part| part.keys().copied()).collect();
    drop(parts);
    all.sort_unstable();
    let mut spans: Vec<(u64, u64)> = Vec::new();
    for (start, end) in all {
        match spans.last_mut() {
            Some(last) if start <= last.1 => last.1 = last.1.max(end),
            _ => spans.push((start, end)),
        }
    }
    spans
}

// ---------------------------------------------------------------- reads

static TOUCHED: Mutex<Vec<u32>> = Mutex::new(Vec::new());
static READ_ON: AtomicU64 = AtomicU64::new(0);
static READ_OFF: AtomicU64 = AtomicU64::new(0);
static READ_BUSY: AtomicU64 = AtomicU64::new(0);
static OUTSIDE: AtomicU64 = AtomicU64::new(0);
static USED_NS: AtomicU64 = AtomicU64::new(0);
/// Ranges over `MAX_READ`: periods that read them, and that wrote them.
static BIG: Mutex<Option<HashMap<(u64, u64), (u32, u32, u32)>>> = Mutex::new(None);
/// Reads in no area, of one segment in `OUTSIDE_EACH`: how often.
static ELSEWHERE: Mutex<Option<HashMap<(u64, u64), u32>>> = Mutex::new(None);
const OUTSIDE_EACH: u64 = 16;
/// The pools read, with the last period that did.
static POOLS: Mutex<Vec<(u64, u64, u32)>> = Mutex::new(Vec::new());

fn pools_on() -> bool {
    #[cfg(test)]
    if TEST_POOLS.load(SeqCst) != 0 {
        return TEST_POOLS.load(SeqCst) == 2;
    }
    crate::live::on(crate::live::Id::HotVramBig)
}

/// From one period that is followed to the next.
fn sample_step() -> u32 {
    if crate::live::on(crate::live::Id::HotVramSample) { SAMPLED } else { 1 }
}

/// The period that `now` counts for.
fn period_of(now: u32) -> u32 {
    let period = now / PERIOD;
    period - period % sample_step()
}

/// Whether segments must tell what they read, too.
pub(crate) fn wants_reads() -> bool {
    running() && (now() / PERIOD).is_multiple_of(sample_step())
}

/// Whether this is the first read of the pool in the period: its pages are
/// marked once, however many segments name it.
fn first_read(start: u64, bytes: u64, period: u32) -> bool {
    let mut pools = lock(&POOLS);
    if let Some(pool) = pools.iter_mut().find(|p| (p.0, p.1) == (start, bytes)) {
        return std::mem::replace(&mut pool.2, period) != period;
    }
    pools.retain(|p| p.2 + 2 * sample_step() > period);
    if pools.len() < 64 {
        pools.push((start, bytes, period));
        return true;
    }
    false
}

/// In tests: 0 follows the live switch, 1 is off, 2 is on.
#[cfg(test)]
static TEST_SWITCH: AtomicU32 = AtomicU32::new(0);
#[cfg(test)]
static TEST_FRAME: AtomicU32 = AtomicU32::new(0);
/// In tests: as `TEST_SWITCH`, for `HOT_VRAM_BIG`.
#[cfg(test)]
static TEST_POOLS: AtomicU32 = AtomicU32::new(0);
/// In tests: the free VRAM, unless 0.
#[cfg(test)]
static TEST_ROOM: AtomicU64 = AtomicU64::new(0);

/// A write came that nobody told of: off until the program ends. What else
/// is not told of cannot be known.
static BROKEN: AtomicBool = AtomicBool::new(false);

/// Who has a say in the protection of a page, for [`broken`]: ours alone, or
/// a read-only page we took as the title's own.
fn guards(area: &Area, index: usize) -> String {
    let start = area.start(index);
    let mut info = MEMORY_BASIC_INFORMATION::default();
    // SAFETY: a query, whatever is there.
    unsafe { VirtualQuery(start as *const _, &mut info, size_of_val(&info)) };
    format!(
        "was_read_only_before={} copy_watch={} protection={:#x} for {:#x} bytes told={}",
        u8::from(area.pages[index].state.load(SeqCst) & KEPT != 0),
        u8::from(crate::copy_backing::write_watch::any_protected(start as u64, (start + PAGE) as u64)),
        info.Protect,
        (info.BaseAddress as usize + info.RegionSize).saturating_sub(start),
        u8::from(crate::live::on(crate::live::Id::HotVramTold)),
    )
}

fn broken(what: &str, start: usize, since: u32, count: u64, guards: &str) {
    if !BROKEN.swap(true, SeqCst) {
        eprintln!(
            "oldwolf hot vram | OFF for this run: {what} {start:#x}, {} frames after it moved | {guards} | {}",
            now().wrapping_sub(since),
            super::describe(start as u64, PAGE as u64),
        );
    } else if count.is_power_of_two() {
        eprintln!("oldwolf hot vram | {what} {start:#x} (n={count})");
    }
}

fn switched_on() -> bool {
    if BROKEN.load(Relaxed) {
        return false;
    }
    #[cfg(test)]
    if TEST_SWITCH.load(SeqCst) != 0 {
        return TEST_SWITCH.load(SeqCst) == 2;
    }
    super::enabled() && crate::live::on(crate::live::Id::HotVram)
}

/// VRAM the blocks hold.
static HELD: AtomicU64 = AtomicU64::new(0);

/// Free VRAM that always stays, and how much more there has to be beside a new
/// block, so that it does not go again at the next small thing.
fn keep() -> (u64, u64) {
    match crate::live::int(crate::live::Id::HotVramFloor) {
        0 => (KEEP, 64 << 20),
        mib => (mib.clamp(192, 512) as u64 * (1 << 20), 32 << 20),
    }
}

fn count_held(blocks: &[Option<Block>]) {
    // One in a hole takes nothing of the room.
    HELD.store(blocks.iter().flatten().filter(|b| !b.hole).count() as u64 * BLOCK_BYTES, SeqCst);
}

pub(crate) fn whole_bytes() -> u64 {
    HELD.load(Relaxed)
}

/// VRAM the blocks took out of the headroom, see `Gpu::heap_usage_and_budget`.
pub(crate) fn lent() -> u64 {
    match HELD.load(Relaxed) {
        0 => 0,
        // With less kept free here, the others must not stop before the
        // blocks give way.
        held => held.min(crate::copy_backing::vram_floor() / 2 + KEEP.saturating_sub(keep().0).min(32 << 20)),
    }
}

/// What textures that nobody samples any more, or not yet, leave free on top of
/// their own reserve. The others may use what the blocks lent them until the
/// blocks give way (run 140: textures made ahead grew by 330 MiB in front of
/// one view, a third of the hot pages went home, and the card needed 5 ms more).
pub(crate) fn claimed() -> u64 {
    if crate::live::on(crate::live::Id::HotVramFirst) { lent() } else { 0 }
}

/// What has to be free outside of the image blocks for another block to come,
/// or for those there are to stay (`HOT_VRAM_FIRST`); 0 when nothing is asked.
pub(crate) fn wanted() -> u64 {
    let held = HELD.load(Relaxed);
    if !crate::live::on(crate::live::Id::HotVramFirst) || held == 0 || held >= WHOLE_BLOCKS as u64 * BLOCK_BYTES {
        return 0;
    }
    let (keep, apart) = keep();
    // The next ones go between the textures: none has to leave for them.
    if holes_kept().is_some_and(|kept| crate::image_memory::local_holes() >= kept + BLOCK_BYTES) {
        return keep + lent();
    }
    // `Gpu::heap_usage_and_budget` counts what is lent as free.
    keep + apart + BLOCK_BYTES + lent()
}

/// `HOT_IN_HOLES`: what stays free between the textures, for them.
fn holes_kept() -> Option<u64> {
    let mib = crate::live::int(crate::live::Id::HotInHoles);
    (mib > 0).then_some((mib as u64) << 20)
}

/// Segments must tell what they read and write.
pub(crate) fn running() -> bool {
    OURS_ALL.load(Relaxed) != 0 || switched_on()
}

fn now() -> u32 {
    #[cfg(test)]
    if TEST_FRAME.load(SeqCst) != 0 {
        return TEST_FRAME.load(SeqCst);
    }
    crate::live::frame() as u32 + 1024
}

/// What one segment reads and writes (`start, bytes, write`), before it is
/// submitted.
pub(crate) fn used(ranges: impl Iterator<Item = (u64, u64, bool)>) {
    if !running() {
        return;
    }
    start_worker();
    let began = Instant::now();
    let now = now();
    let (period, step) = (period_of(now), sample_step());
    let mut wanted = Vec::new();
    let mut wanted_own = Vec::new();
    let mut big = Vec::new();
    let (mut on, mut off, mut busy, mut outside) = (0, 0, 0, 0);
    let owns = own::on();
    let pools = owns || pools_on();
    let widest = if owns { own::MAX_RANGE } else { MAX_POOL };
    static CALLS: AtomicU64 = AtomicU64::new(0);
    let mut elsewhere = CALLS.fetch_add(1, Relaxed).is_multiple_of(OUTSIDE_EACH).then(Vec::new);
    for (start, bytes, write) in ranges.filter(|r| r.1 != 0) {
        let end = start.saturating_add(bytes);
        if bytes > MAX_READ {
            big.push((start, bytes, write));
        }
        if write {
            written(start, end, Cause::Card);
            if owns && bytes <= own::MAX_RANGE {
                own::wrote(start as usize, end as usize, period, now, &mut wanted_own);
            }
            continue;
        }
        if bytes > MAX_READ && !(pools && bytes <= widest && first_read(start, bytes, period)) {
            continue;
        }
        let Some(area) = area_at(start as usize).filter(|a| pools || a.number < FIRST_AREAS) else {
            outside += bytes;
            if let Some(list) = &mut elsewhere {
                list.push((start, bytes));
            }
            continue;
        };
        for index in area.pages_of(start as usize, end as usize) {
            let page = &area.pages[index];
            if bytes <= NEAR && page.near.load(Relaxed) != period {
                page.near.store(period, Relaxed);
            }
            let was = page.read.load(Relaxed);
            if was == period {
                continue;
            }
            page.read.store(period, Relaxed);
            let state = page.state.load(Relaxed);
            if state & BOUND != 0 {
                on += 1;
                continue;
            }
            off += 1;
            if state & OURS != 0 || was + step < period {
                continue;
            }
            if owns && own::wants(page, now) {
                wanted_own.push(area.id(index));
                continue;
            }
            if page.written.load(Relaxed) + QUIET > now {
                busy += 1;
            } else if page.cool.load(Relaxed) <= now {
                wanted.push(area.id(index));
            }
        }
    }
    if !wanted.is_empty() {
        lock(&TOUCHED).append(&mut wanted);
    }
    own::want(wanted_own);
    if let Some(ranges) = elsewhere.filter(|l| !l.is_empty()) {
        let mut list = lock(&ELSEWHERE);
        let list = list.get_or_insert_with(HashMap::new);
        for key in ranges {
            if list.len() < 4096 || list.contains_key(&key) {
                *list.entry(key).or_default() += 1;
            }
        }
    }
    if !big.is_empty() {
        let mut list = lock(&BIG);
        let list = list.get_or_insert_with(HashMap::new);
        for (start, bytes, write) in big {
            if list.len() < 4096 || list.contains_key(&(start, bytes)) {
                let entry = list.entry((start, bytes)).or_default();
                if write {
                    entry.1 += 1;
                } else {
                    entry.0 += 1;
                }
                entry.2 = now;
            }
        }
    }
    READ_ON.fetch_add(on, Relaxed);
    READ_OFF.fetch_add(off, Relaxed);
    READ_BUSY.fetch_add(busy, Relaxed);
    OUTSIDE.fetch_add(outside, Relaxed);
    USED_NS.fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
}

// ---------------------------------------------------------------- slots

/// Where a page's bytes really are.
struct Home {
    section: Arc<Section>,
    handle: usize,
    offset: u64,
    /// Held: an import in use is not let go when it sits idle.
    import: Arc<Buffer>,
}

impl Home {
    fn shown(&self) -> &Shown {
        &self.section.shown[self.offset as usize / PAGE]
    }

    fn bytes(&self) -> Option<*const u8> {
        let base = self.import.coherent_address()?;
        // SAFETY: inside the section, whose size `place` compared.
        Some(unsafe { (base.as_ptr() as *const u8).add(self.offset as usize) })
    }
}

/// One address of a page.
struct Face {
    area: &'static Area,
    index: usize,
    region: Arc<Region>,
    /// A bind to the copy was asked for / was made.
    sent: bool,
    bound: bool,
}

impl Face {
    fn page(&self) -> &'static Page {
        &self.area.pages[self.index]
    }

    fn start(&self) -> usize {
        self.area.start(self.index)
    }

    fn is_armed(&self) -> bool {
        self.page().state.load(SeqCst) & (ARMED | LEAVING) == ARMED
    }

    /// The card reads through this address too.
    fn is_read(&self, periods: u32) -> bool {
        self.page().read.load(Relaxed) + periods + sample_step() > now() / PERIOD
    }

    /// The sparse buffer shows the home here (what the binds left).
    fn shows(&self, home: &Home) -> bool {
        if self.region.buffer.get().is_none() || self.region.broken.load(Acquire) {
            return false;
        }
        let address = self.start();
        let current = lock(&self.region.current);
        current.range(..=address).next_back().is_some_and(|(&at, v)| {
            v.end >= address + PAGE && v.section == home.handle && v.offset + (address - at) as u64 == home.offset
        })
    }
}

/// A page with a slot: on its way into VRAM, or bound there.
struct Moved {
    /// First the one that was asked for, then the others that show it.
    faces: Vec<Face>,
    home: Home,
    /// Of its bytes, taken once it was read-only.
    hash: u64,
    serial: u64,
    /// The card may have read the copy.
    used: bool,
    /// The copy is the truth, see [`own`].
    own: bool,
}

impl Moved {
    fn start(&self) -> usize {
        self.faces[0].start()
    }

    fn is_bound(&self) -> bool {
        self.faces.iter().any(|f| f.bound)
    }

    fn is_armed(&self) -> bool {
        self.faces.iter().all(Face::is_armed)
    }

    fn is_read(&self, periods: u32) -> bool {
        self.faces.iter().any(|f| f.is_read(periods))
    }

    fn leave(&self, cause: Cause) -> bool {
        self.faces.iter().fold(false, |did, f| leave(f.area, f.index, cause) || did)
    }
}

struct Block {
    /// Stands for a section's handle in the binds; never used twice.
    handle: usize,
    buffer: Arc<Buffer>,
    free: Vec<u32>,
    /// Let go, with the work, main bind, and beside bind values the card must be past.
    cooling: VecDeque<(u32, u64, u64, u64)>,
    leaving: bool,
    pages: usize,
    /// It lies between the textures.
    hole: bool,
}

/// One copy: at most one is under way.
struct Flight {
    slots: Vec<u32>,
    /// Slots copied back, to compare (slot, serial).
    back: Vec<(u32, u64)>,
    command: vk::CommandBuffer,
}

struct Hot {
    blocks: [Option<Block>; MAX_BLOCKS],
    slots: Vec<Option<Moved>>,
    serial: u64,
    flight: Option<Flight>,
    /// Binds back that were asked for and not seen made yet.
    going: Vec<u32>,
    /// Let go by the binds being made now.
    replaced: Vec<u32>,
    compare: Option<Vec<(u32, u64)>>,
}

static HOT: Mutex<Hot> = Mutex::new(Hot {
    blocks: [const { None }; MAX_BLOCKS],
    slots: Vec::new(),
    serial: 0,
    flight: None,
    going: Vec::new(),
    replaced: Vec::new(),
    compare: None,
});
/// The device it all is on.
static DEVICE: AtomicU64 = AtomicU64::new(0);
/// A recorded copy waits for the next submit.
static READY: AtomicBool = AtomicBool::new(false);
/// The work value that ends the copy; 0: none submitted.
static FLIGHT_VALUE: AtomicU64 = AtomicU64::new(0);

impl Hot {
    fn block(&mut self, slot: u32) -> &mut Block {
        self.blocks[slot as usize / BLOCK_PAGES].as_mut().expect("a slot in use has its block")
    }

    fn at(&self, slot: u32) -> Option<&Moved> {
        self.slots.get(slot as usize)?.as_ref()
    }

    fn free_slots(&self) -> usize {
        self.blocks.iter().flatten().filter(|b| !b.leaving).map(|b| b.free.len()).sum()
    }

    fn alloc(&mut self) -> Option<u32> {
        self.blocks.iter_mut().flatten().filter(|b| !b.leaving).find_map(|b| b.free.pop())
    }

    /// The page keeps, or has again, its home: its slot is let go.
    fn let_go(&mut self, slot: u32, cause: Cause) {
        let Some(moved) = self.slots[slot as usize].take() else { return };
        moved.leave(cause);
        moved.home.shown().hot.store(0, SeqCst);
        for face in &moved.faces {
            settle(face.area, face.index);
            face.area.copies.fetch_sub(1, SeqCst);
        }
        if moved.used {
            self.replaced.push(slot);
        } else {
            self.block(slot).free.push(slot);
        }
    }

    /// Slots of `replaced`: free once the card is past what may read them (work, main bind, and beside bind).
    fn cool(&mut self, work: u64, bind: u64, beside: u64) {
        for slot in std::mem::take(&mut self.replaced) {
            self.block(slot).cooling.push_back((slot, work, bind, beside));
        }
    }
}

fn is_device(gpu: &Gpu) -> bool {
    DEVICE.load(SeqCst) == gpu.device.handle().as_raw()
}

fn work_done(gpu: &Gpu) -> u64 {
    super::work_counter(gpu)
}

fn bind_done(gpu: &Gpu) -> u64 {
    // SAFETY: a query of our own semaphore.
    super::bind_semaphore(gpu).map_or(0, |s| unsafe { gpu.device.get_semaphore_counter_value(s) }.unwrap_or(0))
}

/// There are binds to make before the next submit.
pub(super) fn waiting(gpu: &Gpu) -> bool {
    if !is_device(gpu) {
        return false;
    }
    let value = FLIGHT_VALUE.load(SeqCst);
    RETURNS.load(SeqCst) || own::has_binds() || value != 0 && work_done(gpu) >= value
}

/// The VRAM block that `handle` stands for.
pub(super) fn block(handle: usize) -> Option<Arc<Buffer>> {
    if handle >> 63 == 0 {
        return None;
    }
    lock(&HOT).blocks.iter().flatten().find(|b| b.handle == handle).map(|b| b.buffer.clone())
}

/// The binds to make now: pages back to their homes, and pages whose copy is
/// done to it. The title's own binds of this flush come after and win.
pub(super) fn take(gpu: &Gpu) -> Vec<Bind> {
    let mut binds = Vec::new();
    if !waiting(gpu) {
        return binds;
    }
    binds.append(&mut own::take_binds());
    let mut guard = lock(&HOT);
    let hot = &mut *guard;
    if RETURNS.swap(false, SeqCst) {
        let mut slots = std::mem::take(&mut hot.going);
        for (i, word) in LEAVERS.iter().enumerate() {
            let mut bits = if word.load(SeqCst) == 0 { 0 } else { word.swap(0, SeqCst) };
            while bits != 0 {
                slots.push(i as u32 * 64 + bits.trailing_zeros());
                bits &= bits - 1;
            }
        }
        slots.sort_unstable();
        slots.dedup();
        let table = TABLE.read().unwrap_or_else(|p| p.into_inner());
        for slot in slots {
            let Some(moved) = hot.slots[slot as usize].as_mut() else { continue };
            // One on its way is looked at when it arrives.
            if !moved.is_bound() || moved.is_armed() {
                continue;
            }
            moved.leave(Cause::Alias);
            let home = &moved.home;
            let there = table
                .as_ref()
                .and_then(|t| t.sections.get(&home.handle))
                .is_some_and(|s| Arc::ptr_eq(s, &home.section));
            for face in moved.faces.iter_mut().filter(|f| f.bound) {
                if !face.area.open.load(SeqCst) {
                    face.bound = false;
                    continue;
                }
                let start = face.start();
                binds.push(Bind {
                    region: face.region.clone(),
                    start,
                    end: start + PAGE,
                    target: there.then_some((home.handle, home.offset)),
                    unordered: false,
                });
            }
            if moved.is_bound() {
                hot.going.push(slot);
            } else {
                hot.let_go(slot, Cause::Remap);
            }
        }
    }
    let value = FLIGHT_VALUE.load(SeqCst);
    if value != 0 && work_done(gpu) >= value {
        FLIGHT_VALUE.store(0, SeqCst);
        if let Some(flight) = hot.flight.take() {
            for slot in flight.slots {
                let handle = hot.block(slot).handle;
                let Some(moved) = hot.slots[slot as usize].as_mut() else { continue };
                let open = moved.faces.iter().all(|f| f.area.open.load(SeqCst));
                if !open || !moved.is_armed() || !moved.faces[0].shows(&moved.home) {
                    hot.let_go(slot, Cause::Remap);
                    continue;
                }
                let home = &moved.home;
                for (i, face) in moved.faces.iter_mut().enumerate() {
                    // An address the card does not read may show the home:
                    // it is the same as long as nobody writes.
                    if i != 0 && !(face.is_read(8) && face.shows(home)) {
                        continue;
                    }
                    face.sent = true;
                    let start = face.start();
                    binds.push(Bind {
                        region: face.region.clone(),
                        start,
                        end: start + PAGE,
                        target: Some((handle, (slot as usize % BLOCK_PAGES * PAGE) as u64)),
                        unordered: false,
                    });
                }
            }
            if !flight.back.is_empty() {
                hot.compare = Some(flight.back);
            }
        }
    }
    binds
}

/// A page in `[start, end)` has a place in VRAM, or is on its way there or back.
pub(super) fn has_slot(region: &Region, start: usize, end: usize) -> bool {
    let Some(area) = region.area.get().and_then(|&n| area(n as usize)) else { return false };
    area.copies.load(SeqCst) != 0 && area.pages_of(start, end).any(|index| area.pages[index].slot.load(SeqCst) != 0)
}

/// A page in `[start, end)` is owned by the card (`HOT_VRAM_OWN`, writable in VRAM).
pub(super) fn has_own(region: &Region, start: usize, end: usize) -> bool {
    let Some(area) = region.area.get().and_then(|&n| area(n as usize)) else { return false };
    area.ours.load(SeqCst) != 0 && area.pages_of(start, end).any(|index| area.pages[index].state.load(SeqCst) & OWN != 0)
}

/// The binds of this flush leave `region` with `runs` (section 0: nothing).
pub(super) fn applied(region: &Region, runs: &[(usize, View)]) {
    let Some(area) = region.area.get().and_then(|&n| area(n as usize)) else { return };
    if area.copies.load(SeqCst) == 0 {
        return;
    }
    let mut guard = lock(&HOT);
    let hot = &mut *guard;
    for &(start, view) in runs {
        for index in area.pages_of(start, view.end) {
            let Some(slot) = area.pages[index].slot.load(SeqCst).checked_sub(1) else { continue };
            let handle = hot.block(slot).handle;
            let Some(moved) = hot.slots[slot as usize].as_mut() else { continue };
            let Some(i) = moved.faces.iter().position(|f| f.index == index && f.area.number == area.number) else {
                continue;
            };
            let offset = view.offset + (area.start(index) - start) as u64;
            let is_home = view.section == moved.home.handle && offset == moved.home.offset;
            let face = &mut moved.faces[i];
            if view.section == handle && offset == (slot as usize % BLOCK_PAGES * PAGE) as u64 {
                (face.bound, face.sent) = (true, false);
                face.page().state.fetch_or(BOUND, SeqCst);
                moved.used = true;
                MOVES.fetch_add(1, Relaxed);
            } else if face.bound || face.sent {
                (face.bound, face.sent) = (false, false);
                if moved.faces.iter().any(|f| f.bound || f.sent) {
                    leave(area, index, Cause::Remap);
                } else {
                    hot.let_go(slot, Cause::Remap);
                }
            } else if i == 0 || !is_home {
                // Its copy is still under way: dropped when that is done. Or
                // an address of a copy shows something else.
                leave(area, index, Cause::Remap);
            }
        }
    }
}

/// The flush is over; `bound`: the main bind value, if one was made.
pub(super) fn flushed(gpu: &Gpu, bound: Option<u64>) {
    if !is_device(gpu) {
        return;
    }
    let work = super::last_work(gpu).map_or(0, |(_, v)| v);
    let beside = super::beside::last(gpu.device.handle());
    let mut guard = lock(&HOT);
    let hot = &mut *guard;
    hot.cool(work, bound.unwrap_or(0), beside);
    let mut going = std::mem::take(&mut hot.going);
    going.retain(|&slot| hot.at(slot).is_some_and(|m| m.is_bound() && !m.is_armed()));
    hot.going = going;
    if !hot.going.is_empty() {
        RETURNS.store(true, SeqCst);
    }
}

/// The copy that waits for a submit, to go at the end of it.
pub(crate) fn copy_for(gpu: &Gpu) -> Option<vk::CommandBuffer> {
    if !READY.load(SeqCst) || !is_device(gpu) || !READY.swap(false, SeqCst) {
        return None;
    }
    lock(&HOT).flight.as_ref().map(|f| f.command)
}

/// The submit with the copy went (`Some`: the work value that ends it) or
/// did not.
pub(crate) fn copy_went(value: Option<u64>) {
    match value {
        Some(value) => FLIGHT_VALUE.store(value, SeqCst),
        None => READY.store(true, SeqCst),
    }
}

// ---------------------------------------------------------------- worker

#[derive(Clone, Copy)]
enum No {
    View,
    Alias,
    Texture,
    Written,
    Protection,
    Elsewhere,
    Changed,
    Full,
    Far,
    Uav,
}
const NOS: [&str; 10] = ["view", "alias", "texture", "written", "protection", "elsewhere", "changed", "full", "far", "uav"];
static REFUSED: [AtomicU64; NOS.len()] = [const { AtomicU64::new(0) }; NOS.len()];
static MOVES: AtomicU64 = AtomicU64::new(0);
static UNSEEN_CPU: AtomicU64 = AtomicU64::new(0);
static UNSEEN_CARD: AtomicU64 = AtomicU64::new(0);
static CHECKED_CPU: AtomicU64 = AtomicU64::new(0);
static CHECKED_CARD: AtomicU64 = AtomicU64::new(0);

fn refuse(area: &Area, index: usize, why: No, frames: u32) {
    REFUSED[why as usize].fetch_add(1, Relaxed);
    area.pages[index].why.store(why as u8 + 1, Relaxed);
    area.pages[index].cool.store(now() + frames, Relaxed);
}

/// 64 KiB, about 4 us. Volatile: the title may be writing them.
fn hash(at: *const u8) -> u64 {
    const M: u64 = 0x9e37_79b9_7f4a_7c15;
    let words = at as *const u64;
    let mut lanes = [1u64, 2, 3, 4];
    let mut i = 0;
    while i < PAGE / 8 {
        for (l, lane) in lanes.iter_mut().enumerate() {
            // SAFETY: the caller has a page here.
            let word = unsafe { words.add(i + l).read_volatile() };
            *lane = (*lane ^ word).wrapping_mul(M).rotate_left(29);
        }
        i += 4;
    }
    lanes.iter().fold(0, |h, l| (h ^ l).wrapping_mul(M).rotate_left(31))
}

/// The one view that shows the whole page, and what is behind it.
fn place(table: &Table, area: &Area, start: usize) -> Result<(Home, Arc<Region>), No> {
    let (at, view) = super::find(&table.views, start, PAGE).ok_or(No::View)?;
    let offset = view.offset + (start - at) as u64;
    let section = table.sections.get(&view.section).ok_or(No::View)?;
    if !offset.is_multiple_of(PAGE as u64) || offset + PAGE as u64 > section.size || !section.alive.load(Acquire) {
        return Err(No::View);
    }
    let import = section.buffer.read().unwrap_or_else(|p| p.into_inner()).clone().ok_or(No::View)?;
    let region = super::region_of(&table.regions, start, start + PAGE).ok_or(No::View)?;
    if region.area.get() != Some(&area.number) || region.broken.load(Acquire) || region.buffer.get().is_none() {
        return Err(No::Elsewhere);
    }
    let home = Home { section: section.clone(), handle: view.section, offset, import };
    Ok((home, region.clone()))
}

/// Every address that shows `home`, `area[index]` first.
fn faces(table: &Table, area: &'static Area, index: usize, home: &Home, region: Arc<Region>) -> Result<Vec<Face>, No> {
    let mut all = home.shown().addresses().ok_or(No::Alias)?;
    if all.len() > FEW_FACES && !own::on() {
        return Err(No::Alias);
    }
    let start = area.start(index);
    let at = all.iter().position(|&a| a == start).ok_or(No::Alias)?;
    all.swap(0, at);
    let mut faces = vec![Face { area, index, region, sent: false, bound: false }];
    for &start in &all[1..] {
        let (at, view) = super::find(&table.views, start, PAGE).ok_or(No::Alias)?;
        if view.section != home.handle || view.offset + (start - at) as u64 != home.offset {
            return Err(No::Alias);
        }
        let region = super::region_of(&table.regions, start, start + PAGE).ok_or(No::Far)?;
        let area = area_of(region).filter(|a| a.open.load(SeqCst)).ok_or(No::Far)?;
        if !(start - area.base).is_multiple_of(PAGE) {
            return Err(No::Far);
        }
        let index = (start - area.base) / PAGE;
        faces.push(Face { area, index, region: region.clone(), sent: false, bound: false });
    }
    Ok(faces)
}

fn is_quiet(area: &Area, index: usize, now: u32) -> bool {
    let (start, page) = (area.start(index), &area.pages[index]);
    page.written.load(SeqCst) + QUIET <= now
        && !lock(&WIDE).iter().any(|&(a, b, at)| a < start + PAGE && start < b && at + QUIET > now)
}

/// The page may move, as far as can be seen; the hash of its bytes.
fn look(id: u32, now: u32) -> Option<u64> {
    let (area, index) = page_of(id)?;
    let page = &area.pages[index];
    if !area.open.load(SeqCst) || page.state.load(SeqCst) != 0 || page.cool.load(Relaxed) > now {
        return None;
    }
    if !is_quiet(area, index, now) {
        refuse(area, index, No::Written, 16);
        return None;
    }
    let home = {
        let table = TABLE.read().unwrap_or_else(|p| p.into_inner());
        place(table.as_ref()?, area, area.start(index))
    };
    match home {
        Ok((home, _)) => home.bytes().map(hash),
        Err(why) => {
            refuse(area, index, why, 64);
            None
        }
    }
}

/// The hash of a page's bytes as they are now, whoever writes them.
fn bytes_now(id: u32) -> Option<u64> {
    let (area, index) = page_of(id)?;
    let home = {
        let table = TABLE.read().unwrap_or_else(|p| p.into_inner());
        place(table.as_ref()?, area, area.start(index)).ok()?.0
    };
    home.bytes().map(hash)
}

struct Copy {
    from: vk::Buffer,
    from_offset: u64,
    to: vk::Buffer,
    to_offset: u64,
}

struct Worker {
    known: HashSet<u32>,
    first: VecDeque<u32>,
    second: VecDeque<(u32, u64, u32)>,
    pool: vk::CommandPool,
    command: vk::CommandBuffer,
    readback: Option<Buffer>,
    cursor: usize,
    back_cursor: usize,
    started: Option<u32>,
    room_at: Option<Instant>,
    room: u64,
    back_at: Instant,
    line_at: Instant,
    line: [u64; 5],
    line_frame: u32,
    big_at: Instant,
    /// `HOT_VRAM_BIG` in the last round.
    pools: bool,
    /// `HOT_BESIDE_TEXTURES` in the last round.
    beside: bool,
    /// Pages said to be written by the card, and pages under a descriptor to
    /// write them, with their bytes at the last report.
    samples: [Vec<(u32, u64)>; 2],
}
static WORKER: Mutex<Option<Worker>> = Mutex::new(None);

fn start_worker() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    if cfg!(test) {
        return;
    }
    ONCE.call_once(|| {
        let made = std::thread::Builder::new().name("hot-vram".into()).spawn(|| {
            loop {
                std::thread::sleep(Duration::from_millis(10));
                let gpu = lock(&super::GPUS).iter().rev().find_map(std::sync::Weak::upgrade);
                if let Some(gpu) = gpu {
                    step(&gpu);
                }
            }
        });
        if let Err(error) = made {
            eprintln!("oldwolf hot vram | no worker: {error}");
        }
    });
}

fn cap_blocks() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let cap = *CAP.get_or_init(|| (super::env_u64("OLDWOLF_HOT_VRAM_MB", 512) * (1 << 20) / BLOCK_BYTES).clamp(1, WHOLE_BLOCKS as u64) as usize);
    if own::on() { whole_blocks() } else { cap }
}

/// `HOT_BLOCKS`: how many blocks of their own there may be; those over `WHOLE_BLOCKS` stand where holes would.
fn whole_blocks() -> usize {
    (crate::live::int(crate::live::Id::HotBlocks) as usize).clamp(WHOLE_BLOCKS, MAX_BLOCKS)
}

/// One round of the worker.
fn step(gpu: &Arc<Gpu>) {
    let mut worker = lock(&WORKER);
    let on = switched_on();
    if worker.is_none() {
        if !on {
            return;
        }
        *worker = Worker::new(gpu);
    }
    let Some(w) = worker.as_mut() else { return };
    DEVICE.store(gpu.device.handle().as_raw(), SeqCst);
    let now = now();
    lock(&WIDE).retain(|w| w.2 + 64 > now);
    w.reclaim(gpu);
    if !on {
        own::stop();
        w.stop();
        return;
    }
    let started = *w.started.get_or_insert(now);
    // Off again: what came by it goes home, the others come back by themselves.
    let fewer = std::mem::replace(&mut w.pools, pools_on()) && !w.pools;
    let was = std::mem::replace(&mut w.beside, beside_textures());
    if w.beside {
        BESIDE_ONCE.store(true, SeqCst);
    }
    if (was && !w.beside) || fewer {
        for moved in lock(&HOT).slots.iter().flatten() {
            moved.leave(Cause::Off);
        }
    }
    w.look_at_room(gpu);
    // Writes from before the switch were not told.
    if now - started > QUIET {
        w.choose(gpu, now);
    } else {
        lock(&TOUCHED).clear();
    }
    if !own::on() {
        own::stop();
    } else if now - started > QUIET {
        own::round(w, gpu, now);
    }
    w.check_homes();
    w.check_copies();
    w.print();
}

impl Worker {
    fn new(gpu: &Arc<Gpu>) -> Option<Worker> {
        // SAFETY: our own pool and command buffer, kept for the process.
        let made = unsafe {
            gpu.device
                .create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family), None)
                .and_then(|pool| {
                    let info = vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1);
                    Ok((pool, gpu.device.allocate_command_buffers(&info)?[0]))
                })
        };
        let (pool, command) = made.inspect_err(|e| eprintln!("oldwolf hot vram | no command buffer: {e:?}")).ok()?;
        let readback = Buffer::new(gpu, (BACK * PAGE) as u64, crate::memory::Placement::Mapped)
            .inspect_err(|e| eprintln!("oldwolf hot vram | no readback: {e:#}"))
            .ok();
        Some(Worker {
            known: HashSet::new(),
            first: VecDeque::new(),
            second: VecDeque::new(),
            pool,
            command,
            readback,
            cursor: 0,
            back_cursor: 0,
            started: None,
            room_at: None,
            room: 0,
            back_at: Instant::now(),
            line_at: Instant::now(),
            line: [0; 5],
            line_frame: now(),
            big_at: Instant::now(),
            pools: false,
            beside: false,
            samples: Default::default(),
        })
    }

    /// Slots the card is past, and blocks nothing is in any more.
    fn reclaim(&mut self, gpu: &Arc<Gpu>) {
        let (work, bind, beside) = (work_done(gpu), bind_done(gpu), super::beside::done(gpu));
        let mut empty = Vec::new();
        {
            let mut hot = lock(&HOT);
            for at in hot.blocks.iter_mut() {
                let Some(block) = at else { continue };
                while let Some(&(slot, w, b, bs)) = block.cooling.front()
                    && w <= work
                    && b <= bind
                    && bs <= beside
                {
                    block.cooling.pop_front();
                    block.free.push(slot);
                }
                if block.leaving && block.free.len() == block.pages {
                    empty.extend(at.take().map(|b| b.buffer));
                }
            }
            if !empty.is_empty() {
                count_held(&hot.blocks);
            }
        }
        if !empty.is_empty() {
            super::retire(gpu, super::Retiring { buffers: empty, ..Default::default() });
        }
    }

    /// Switched off: everything goes home.
    fn stop(&mut self) {
        self.started = None;
        self.known.clear();
        self.first.clear();
        self.second.clear();
        lock(&TOUCHED).clear();
        let mut guard = lock(&HOT);
        let hot = &mut *guard;
        if READY.swap(false, SeqCst)
            && let Some(flight) = hot.flight.take()
        {
            for slot in flight.slots {
                hot.let_go(slot, Cause::Off);
            }
        }
        for moved in hot.slots.iter().flatten() {
            moved.leave(Cause::Off);
        }
        hot.compare = None;
        for block in hot.blocks.iter_mut().flatten() {
            block.leaving = true;
        }
    }

    /// Images come first: when free VRAM runs low, blocks are given up.
    fn look_at_room(&mut self, gpu: &Arc<Gpu>) {
        if self.room_at.is_some_and(|at| at.elapsed() < Duration::from_millis(500)) {
            return;
        }
        self.room_at = Some(Instant::now());
        self.room = gpu
            .primary_vram()
            .and_then(|(heap, _)| gpu.driver_usage_and_budget(heap))
            .map_or(0, |(usage, budget)| budget.saturating_sub(usage));
        #[cfg(test)]
        if TEST_ROOM.load(SeqCst) != 0 {
            self.room = TEST_ROOM.load(SeqCst);
        }
        let mut guard = lock(&HOT);
        let hot = &mut *guard;
        // A page that was still on its way when its block was given up is
        // asked again here.
        let mut leaving = false;
        for (i, block) in hot.blocks.iter().enumerate() {
            if block.as_ref().is_some_and(|b| b.leaving) {
                leaving |= !block.as_ref().is_some_and(|b| b.hole);
                for moved in hot.slots.iter().skip(i * BLOCK_PAGES).take(BLOCK_PAGES).flatten() {
                    moved.leave(Cause::Room);
                }
            }
        }
        self.leave_holes(hot);
        let keep = keep().0;
        if leaving || self.room >= keep {
            return;
        }
        // The one the card reads least of.
        let least = (0..MAX_BLOCKS)
            .filter(|&i| hot.blocks[i].as_ref().is_some_and(|b| !b.hole))
            .min_by_key(|i| {
                let block = hot.slots.iter().skip(i * BLOCK_PAGES).take(BLOCK_PAGES).flatten();
                // What the card writes too goes last.
                block.map(|m| if m.own { 1000 } else { usize::from(m.is_read(8)) }).sum::<usize>()
            });
        let least = least.filter(|&i| {
            let block = hot.slots.iter().skip(i * BLOCK_PAGES).take(BLOCK_PAGES).flatten();
            self.room < keep / 2 || block.filter(|m| m.own).count() < BLOCK_PAGES / 8
        });
        if let Some(i) = least {
            hot.blocks[i].as_mut().expect("just found").leaving = true;
            for moved in hot.slots.iter().skip(i * BLOCK_PAGES).take(BLOCK_PAGES).flatten() {
                moved.leave(Cause::Room);
            }
        }
    }

    /// The textures want their holes back: the blocks there that are read least
    /// go, as many as it takes.
    fn leave_holes(&mut self, hot: &mut Hot) {
        let Hot { blocks, slots, .. } = hot;
        if !blocks.iter().flatten().any(|b| b.hole) {
            return;
        }
        let kept = holes_kept();
        let free = crate::image_memory::local_holes();
        // What is on its way out already.
        let going: usize = blocks.iter().flatten().filter(|b| b.hole && b.leaving).map(|b| b.pages).sum();
        let free = free + (going * PAGE) as u64;
        let mut lacks = match kept {
            None => u64::MAX,
            Some(kept) if free < kept / 2 => kept - free,
            Some(_) => return,
        };
        let pages = |i: usize| slots.iter().skip(i * BLOCK_PAGES).take(BLOCK_PAGES).flatten();
        let mut all: Vec<_> = (0..MAX_BLOCKS)
            .filter(|&i| blocks[i].as_ref().is_some_and(|b| b.hole && !b.leaving))
            .map(|i| (pages(i).map(|m| if m.own { 4 } else { usize::from(m.is_read(8)) }).sum::<usize>(), i))
            .collect();
        all.sort_unstable();
        for (_, i) in all {
            if lacks == 0 {
                break;
            }
            let block = blocks[i].as_mut().expect("just found");
            block.leaving = true;
            lacks = lacks.saturating_sub((block.pages * PAGE) as u64);
            for moved in pages(i) {
                moved.leave(Cause::Room);
            }
        }
    }

    /// The memory types that pages of the title's regions can be bound to.
    fn types(gpu: &Gpu) -> Option<u32> {
        let sparse = {
            let table = TABLE.read().unwrap_or_else(|p| p.into_inner());
            table.as_ref().and_then(|t| t.regions.values().find_map(|r| r.buffer.get().cloned()))
        }?;
        // SAFETY: a query on a live buffer.
        Some(unsafe { gpu.device.get_buffer_memory_requirements(sparse.handle) }.memory_type_bits)
    }

    /// Room for more pages; how many.
    fn grow(&mut self, gpu: &Arc<Gpu>, keep: u64) -> usize {
        if self.grow_whole(gpu, keep) { BLOCK_PAGES } else { self.grow_in_hole(gpu) }
    }

    /// One more block between the textures, if they have enough without it.
    fn grow_in_hole(&mut self, gpu: &Arc<Gpu>) -> usize {
        let Some(kept) = holes_kept() else { return 0 };
        if crate::image_memory::local_holes() < kept + BLOCK_BYTES {
            return 0;
        }
        let at = lock(&HOT).blocks.iter().skip(WHOLE_BLOCKS).position(Option::is_none);
        let (Some(at), Some(types)) = (at.map(|at| at + WHOLE_BLOCKS), Self::types(gpu)) else { return 0 };
        let hole = gpu
            .image_pool
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take_hole(gpu, types, PAGE as u64, LEAST_HOLE, BLOCK_BYTES);
        let Some(hole) = hole else { return 0 };
        let pages = hole.bytes() as usize / PAGE;
        match Buffer::in_hole(gpu, hole) {
            Ok(buffer) => {
                Self::add(at, Arc::new(buffer), pages, true);
                pages
            }
            Err(error) => {
                eprintln!("oldwolf hot vram | no block in a hole: {error:#}");
                0
            }
        }
    }

    fn add(at: usize, buffer: Arc<Buffer>, pages: usize, hole: bool) {
        let mut guard = lock(&HOT);
        let hot = &mut *guard;
        hot.serial += 1;
        let first = (at * BLOCK_PAGES) as u32;
        hot.blocks[at] = Some(Block {
            handle: 1 << 63 | hot.serial as usize,
            buffer,
            free: (first..first + pages as u32).rev().collect(),
            cooling: VecDeque::new(),
            leaving: false,
            pages,
            hole,
        });
        count_held(&hot.blocks);
        if hot.slots.len() < (at + 1) * BLOCK_PAGES {
            hot.slots.resize_with((at + 1) * BLOCK_PAGES, || None);
        }
    }

    /// One more block, if there is room for it above `keep`.
    fn grow_whole(&mut self, gpu: &Arc<Gpu>, keep: u64) -> bool {
        let apart = self::keep().1;
        let at = {
            let hot = lock(&HOT);
            let used = hot.blocks.iter().flatten().filter(|b| !b.hole).count();
            if used >= cap_blocks() || self.room < keep + apart + BLOCK_BYTES {
                return false;
            }
            hot.blocks.iter().position(Option::is_none)
        };
        let (Some(at), Some(types)) = (at, Self::types(gpu)) else { return false };
        let buffer = match Buffer::block(gpu, BLOCK_BYTES, types) {
            Ok(buffer) => Arc::new(buffer),
            Err(error) => {
                eprintln!("oldwolf hot vram | no block: {error:#}");
                self.room = 0;
                return false;
            }
        };
        self.room = self.room.saturating_sub(BLOCK_BYTES);
        Self::add(at, buffer, BLOCK_PAGES, false);
        true
    }

    /// Pages that were read again and again and look the same twice move.
    fn choose(&mut self, gpu: &Arc<Gpu>, now: u32) {
        for id in std::mem::take(&mut *lock(&TOUCHED)) {
            if self.known.len() < 1 << 16 && self.known.insert(id) {
                self.first.push_back(id);
            }
        }
        let mut looks = LOOKS;
        let (idle, mut free) = {
            let hot = lock(&HOT);
            (hot.flight.is_none(), hot.free_slots())
        };
        let ripe = |w: &Worker| w.second.front().is_some_and(|&(_, _, at)| now - at >= GAP);
        if idle && ripe(self) && free < FLIGHT {
            let more = self.grow(gpu, keep().0);
            free += more;
            if more == 0 && free == 0 {
                self.make_room();
            }
        }
        // Under a descriptor to write it, a page is for `own` to look at: no
        // need to read all its bytes twice first.
        let spans = if own::on() { writable_spans() } else { Vec::new() };
        let is_uav = |id: u32| {
            let Some((area, index)) = page_of(id).filter(|_| !spans.is_empty()) else { return false };
            let start = area.start(index) as u64;
            let next = spans.partition_point(|s| s.1 <= start);
            let is = spans.get(next).is_some_and(|s| s.0 < start + PAGE as u64);
            if is {
                refuse(area, index, No::Uav, 256);
            }
            is
        };
        let mut chosen = Vec::new();
        while idle && looks != 0 && chosen.len() < free.min(FLIGHT) && ripe(self) {
            let Some((id, was, _)) = self.second.pop_front() else { break };
            self.known.remove(&id);
            looks -= 1;
            match look(id, now) {
                Some(is) if is == was => chosen.push(id),
                Some(_) => {
                    if let Some((area, index)) = page_of(id) {
                        refuse(area, index, No::Changed, 64);
                    }
                }
                None => {}
            }
        }
        while looks != 0
            && let Some(id) = self.first.pop_front()
        {
            if is_uav(id) {
                self.known.remove(&id);
                continue;
            }
            looks -= 1;
            match look(id, now) {
                Some(is) => self.second.push_back((id, is, now)),
                None => {
                    self.known.remove(&id);
                }
            }
        }
        if idle {
            self.send(gpu, chosen, now);
        }
    }

    /// No slot is free: the ones nobody reads any more go, the others wait.
    fn make_room(&mut self) {
        REFUSED[No::Full as usize].fetch_add(self.second.len() as u64, Relaxed);
        self.known.clear();
        self.first.clear();
        self.second.clear();
        let hot = lock(&HOT);
        let cold = hot
            .slots
            .iter()
            .flatten()
            .filter(|m| m.is_bound() && !m.is_read(COLD))
            .take(FLIGHT);
        for moved in cold {
            moved.leave(Cause::Cold);
        }
    }

    /// Makes the pages read-only and records their copy for the next submit.
    fn send(&mut self, gpu: &Arc<Gpu>, mut chosen: Vec<u32>, now: u32) {
        chosen.sort_unstable();
        let armed = arm(&chosen, now);
        let hashed: Vec<_> = armed.into_iter().map(|(faces, home)| {
            let hash = home.bytes().map_or(0, hash);
            (faces, home, hash)
        }).collect();
        let mut copies = Vec::new();
        let mut slots = Vec::new();
        let mut back = Vec::new();
        {
            let mut guard = lock(&HOT);
            let hot = &mut *guard;
            if crate::live::on(crate::live::Id::BindJoined) {
                // Pages side by side get places side by side, and are one piece to bind.
                hot.blocks.iter_mut().flatten().for_each(|b| b.free.sort_unstable_by_key(|&slot| std::cmp::Reverse(slot)));
            }
            for (faces, home, hash) in hashed {
                let Some(slot) = hot.alloc() else {
                    leave(faces[0].area, faces[0].index, Cause::Room);
                    home.shown().hot.store(0, SeqCst);
                    faces.iter().for_each(|f| settle(f.area, f.index));
                    continue;
                };
                hot.serial += 1;
                for face in &faces {
                    face.area.copies.fetch_add(1, SeqCst);
                    face.page().since.store(now, Relaxed);
                    face.page().slot.store(slot + 1, SeqCst);
                }
                copies.push(Copy {
                    from: home.import.handle,
                    from_offset: home.offset,
                    to: hot.block(slot).buffer.handle,
                    to_offset: (slot as usize % BLOCK_PAGES * PAGE) as u64,
                });
                let serial = hot.serial;
                hot.slots[slot as usize] = Some(Moved { faces, home, hash, serial, used: false, own: false });
                slots.push(slot);
            }
            // A few copies come back, to be compared with what went.
            if let Some(readback) = &self.readback
                && hot.compare.is_none()
                && self.back_at.elapsed() > Duration::from_millis(500)
                && !hot.slots.is_empty()
            {
                self.back_at = Instant::now();
                for _ in 0..hot.slots.len() {
                    if back.len() == BACK {
                        break;
                    }
                    self.back_cursor = (self.back_cursor + 1) % hot.slots.len();
                    let slot = self.back_cursor as u32;
                    let Some(serial) = hot.at(slot).filter(|m| !m.own && m.is_bound() && m.is_armed()).map(|m| m.serial) else {
                        continue;
                    };
                    copies.push(Copy {
                        from: hot.block(slot).buffer.handle,
                        from_offset: (slot as usize % BLOCK_PAGES * PAGE) as u64,
                        to: readback.handle,
                        to_offset: (back.len() * PAGE) as u64,
                    });
                    back.push((slot, serial));
                }
            }
        }
        if copies.is_empty() {
            return;
        }
        let recorded = record(gpu, self.pool, self.command, &[&copies], |_| {});
        let mut guard = lock(&HOT);
        let hot = &mut *guard;
        if let Err(error) = recorded {
            eprintln!("oldwolf hot vram | no copy: {error:?}");
            for slot in slots {
                hot.let_go(slot, Cause::Room);
            }
            return;
        }
        hot.flight = Some(Flight { slots, back, command: self.command });
        READY.store(true, SeqCst);
    }

    /// Homes must still hold what was copied: a write nobody told of.
    fn check_homes(&mut self) {
        let mut list = Vec::new();
        {
            let hot = lock(&HOT);
            for _ in 0..hot.slots.len() {
                if list.len() == CHECKS {
                    break;
                }
                self.cursor = (self.cursor + 1) % hot.slots.len();
                if let Some(m) = hot.at(self.cursor as u32)
                    && !m.own
                    && m.is_bound()
                    && m.is_armed()
                    && let Some(at) = m.home.bytes()
                {
                    list.push((m.faces[0].area, m.faces[0].index, m.home.import.clone(), at as usize, m.hash, self.cursor as u32, m.serial));
                }
            }
        }
        for (area, index, _import, at, was, slot, serial) in list {
            CHECKED_CPU.fetch_add(1, Relaxed);
            if hash(at as *const u8) == was {
                continue;
            }
            let same = lock(&HOT).at(slot).is_some_and(|m| m.serial == serial && m.is_armed());
            let guards = guards(area, index);
            if same && leave(area, index, Cause::Check) {
                let n = UNSEEN_CPU.fetch_add(1, Relaxed) + 1;
                broken("a write nobody told of at", area.start(index), area.pages[index].since.load(Relaxed), n, &guards);
            }
        }
    }

    /// Copies must still hold what went in: a write of the card nobody told
    /// of went there instead of the home.
    fn check_copies(&mut self) {
        let Some(list) = lock(&HOT).compare.take() else { return };
        let Some(base) = self.readback.as_ref().and_then(|b| b.mapping()) else { return };
        for (i, (slot, serial)) in list.into_iter().enumerate() {
            // SAFETY: the copy into the mapped buffer is done.
            let is = hash(unsafe { (base.as_ptr() as *const u8).add(i * PAGE) });
            let hot = lock(&HOT);
            let Some(m) = hot.at(slot).filter(|m| m.serial == serial) else { continue };
            CHECKED_CARD.fetch_add(1, Relaxed);
            if is != m.hash && m.is_armed() && m.leave(Cause::Check) {
                let n = UNSEEN_CARD.fetch_add(1, Relaxed) + 1;
                let (start, since) = (m.start(), m.faces[0].page().since.load(Relaxed));
                drop(hot);
                broken("the card wrote the copy of", start, since, n, "");
            }
        }
    }

    fn print(&mut self) {
        let since = self.line_at.elapsed();
        if since < Duration::from_secs(10) {
            return;
        }
        self.line_at = Instant::now();
        let (bound, blocks, in_holes, holes_mib) = {
            let hot = lock(&HOT);
            let holes = || hot.blocks.iter().flatten().filter(|b| b.hole);
            (hot.slots.iter().flatten().filter(|m| m.is_bound()).count(), hot.blocks.iter().flatten().filter(|b| !b.hole).count(),
                holes().count(), holes().map(|b| b.pages).sum::<usize>() * PAGE >> 20)
        };
        let all = [&READ_ON, &READ_OFF, &READ_BUSY, &OUTSIDE, &USED_NS].map(|c| c.load(Relaxed));
        let part = std::array::from_fn::<_, 5, _>(|i| all[i] - self.line[i]);
        self.line = all;
        let periods = ((now() - self.line_frame) / PERIOD / sample_step()).max(1) as u64;
        self.line_frame = now();
        let named = |names: &[&str], counts: &[AtomicU64]| {
            let list: Vec<_> = names
                .iter()
                .zip(counts)
                .filter(|(_, c)| c.load(Relaxed) != 0)
                .map(|(n, c)| format!("{n}={}", c.load(Relaxed)))
                .collect();
            list.join(" ")
        };
        eprintln!(
            "oldwolf hot vram | card_mib={} blocks={blocks} in_holes={in_holes} in_holes_mib={holes_mib} room_mib={} moves={} | pages read each {PERIOD} frames: card={} system={} (busy={}) share={:.0}% outside_mib={} | back {} | written {} | refused {} | queue={}/{} | checked home={} copy={} bad home={} copy={} | used_ms_per_s={:.2}",
            bound * PAGE >> 20,
            self.room >> 20,
            MOVES.load(Relaxed),
            part[0] / periods,
            part[1] / periods,
            part[2] / periods,
            100.0 * part[0] as f64 / (part[0] + part[1]).max(1) as f64,
            (part[3] / periods) >> 20,
            named(&CAUSES, &LEFT),
            named(&CAUSES, &WROTE),
            named(&NOS, &REFUSED),
            self.first.len(),
            self.second.len(),
            CHECKED_CPU.load(Relaxed),
            CHECKED_CARD.load(Relaxed),
            UNSEEN_CPU.load(Relaxed),
            UNSEEN_CARD.load(Relaxed),
            part[4] as f64 / 1e6 / since.as_secs_f64(),
        );
        own::print(&named);
        self.census(&named);
        if self.big_at.elapsed() < Duration::from_secs(30) {
            return;
        }
        self.big_at = Instant::now();
        let short = |start: u64, bytes: u64| {
            let mut text = super::describe(start, bytes.min(PAGE as u64));
            text.truncate(150);
            text
        };
        let mut elsewhere: Vec<_> = lock(&ELSEWHERE).take().unwrap_or_default().into_iter().collect();
        elsewhere.sort_unstable_by_key(|&((_, bytes), reads)| std::cmp::Reverse(bytes.saturating_mul(reads as u64)));
        eprintln!(
            "oldwolf hot vram outside | ranges={} areas={} without_a_place={}",
            elsewhere.len(), AREA_COUNT.load(Relaxed), AREAS_FULL.load(Relaxed),
        );
        for &((start, bytes), reads) in elsewhere.iter().take(12) {
            let area = area_at(start as usize).map(|a| a.number);
            eprintln!(
                "oldwolf hot vram outside | {start:#x} kib={} reads={reads} area={area:?} | {}",
                bytes >> 10, short(start, bytes),
            );
        }
        let mut big: Vec<_> = lock(&BIG).take().unwrap_or_default().into_iter().collect();
        big.sort_unstable_by_key(|&((_, bytes), (reads, _, _))| std::cmp::Reverse(bytes.saturating_mul(reads as u64)));
        for ((start, bytes), (reads, writes, _)) in big.iter().take(12) {
            let end = start.saturating_add(*bytes) as usize;
            let (mut on, mut all) = (0, 0);
            if let Some(area) = area_at(*start as usize) {
                for index in area.pages_of(*start as usize, end) {
                    all += 1;
                    on += u32::from(area.pages[index].state.load(Relaxed) & BOUND != 0);
                }
            }
            eprintln!(
                "oldwolf hot vram big | {start:#x} mib={:.1} reads={reads} writes={writes} pages={all} on_card={on} | {}",
                *bytes as f64 / 1048576.0, short(*start, *bytes),
            );
        }
    }

    /// Of the pages read lately: where they are, and why not on the card.
    fn census(&mut self, named: &dyn Fn(&[&str], &[AtomicU64]) -> String) {
        const SAMPLES: usize = 128;
        let (now, period) = (now(), now() / PERIOD);
        let busy = [const { AtomicU64::new(0) }; CAUSES.len()];
        let no = [const { AtomicU64::new(0) }; NOS.len()];
        let (mut on, mut moving, mut other, mut late) = (0, 0, 0, 0);
        // Of the same pages those that a small range reads.
        let near = [const { AtomicU64::new(0) }; CAUSES.len()];
        let no_near = [const { AtomicU64::new(0) }; NOS.len()];
        let (mut on_near, mut other_near) = (0, 0);
        let mut runs: Vec<(usize, usize, usize)> = Vec::new();
        let mut found: [Vec<u32>; 2] = Default::default();
        for area in areas() {
            for (index, page) in area.pages.iter().enumerate() {
                let read = page.read.load(Relaxed);
                if read == 0 || read + 1 + sample_step() < period {
                    continue;
                }
                late += u64::from(area.number >= FIRST_AREAS);
                let close = u64::from(page.near.load(Relaxed) + 1 + sample_step() >= period);
                let state = page.state.load(Relaxed);
                let by = page.by.load(Relaxed) as usize;
                let why = page.why.load(Relaxed) as usize;
                if close != 0 && state & (BOUND | OURS) == 0 {
                    let start = area.start(index);
                    match runs.last_mut() {
                        Some(run) if run.0 + run.1 == start && run.2 == why => run.1 += PAGE,
                        _ => runs.push((start, PAGE, why)),
                    }
                }
                if state & BOUND != 0 {
                    on += 1;
                    on_near += close;
                } else if state & OURS != 0 {
                    moving += 1;
                } else if page.written.load(Relaxed) + QUIET > now && by != 0 {
                    busy[by - 1].fetch_add(1, Relaxed);
                    near[by - 1].fetch_add(close, Relaxed);
                    if by - 1 == Cause::Card as usize {
                        found[0].push(area.id(index));
                    }
                } else if page.cool.load(Relaxed) > now && why != 0 {
                    no[why - 1].fetch_add(1, Relaxed);
                    no_near[why - 1].fetch_add(close, Relaxed);
                    if why - 1 == No::Uav as usize {
                        found[1].push(area.id(index));
                    }
                } else {
                    other += 1;
                    other_near += close;
                }
            }
        }
        runs.sort_unstable_by_key(|run| std::cmp::Reverse(run.1));
        let longest: Vec<_> = runs.iter().take(12)
            .map(|run| format!("{:#x}+{}k {}", run.0, run.1 >> 10, run.2.checked_sub(1).map_or("-", |why| NOS[why])))
            .collect();
        eprintln!(
            "oldwolf hot vram near | of them read by a range of at most {} KiB: on_card={on_near} other={other_near} | written by {} | refused {} | in system memory: {} runs, {}",
            NEAR >> 10, named(&CAUSES, &near), named(&NOS, &no_near), runs.len(), longest.join("; "),
        );
        // Are they written at all? The card is only said to write them.
        let mut same = [(0, 0); 2];
        for (i, list) in found.into_iter().enumerate() {
            let was = std::mem::take(&mut self.samples[i]);
            for &(id, hash) in &was {
                if let Some(is) = bytes_now(id) {
                    same[i].1 += 1;
                    same[i].0 += u32::from(is == hash);
                }
            }
            let step = list.len().div_ceil(SAMPLES).max(1);
            self.samples[i] = list.iter().step_by(step).filter_map(|&id| Some((id, bytes_now(id)?))).collect();
        }
        eprintln!(
            "oldwolf hot vram census | pages read lately: on_card={on} moving={moving} other={other} in_later_areas={late} | written by {} | refused {} | the same bytes 10 s later: said to be written by the card {}/{}, under a descriptor to write {}/{}",
            named(&CAUSES, &busy), named(&NOS, &no), same[0].0, same[0].1, same[1].0, same[1].1,
        );
    }
}

/// Copies of whole pages, behind all the card did and before all it will do.
/// `groups` come one after the other, then `more`.
fn record(
    gpu: &Gpu,
    pool: vk::CommandPool,
    command: vk::CommandBuffer,
    groups: &[&[Copy]],
    more: impl FnOnce(vk::CommandBuffer),
) -> Result<(), vk::Result> {
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    let d = &gpu.device;
    let barrier = |src: (S, A), dst: (S, A)| {
        let barrier = [vk::MemoryBarrier2::default()
            .src_stage_mask(src.0)
            .src_access_mask(src.1)
            .dst_stage_mask(dst.0)
            .dst_access_mask(dst.1)];
        // SAFETY: our command buffer, being recorded.
        unsafe { d.cmd_pipeline_barrier2(command, &vk::DependencyInfo::default().memory_barriers(&barrier)) };
    };
    // SAFETY: the last submit of the pool is done, which the caller asked;
    // every buffer is held by its slot, its block or the worker.
    unsafe {
        d.reset_command_pool(pool, vk::CommandPoolResetFlags::empty())?;
        let once = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        d.begin_command_buffer(command, &once)?;
        barrier((S::ALL_COMMANDS, A::MEMORY_WRITE), (S::ALL_COMMANDS, A::MEMORY_READ | A::MEMORY_WRITE));
        for (group, copies) in groups.iter().enumerate() {
            if group != 0 {
                barrier((S::ALL_TRANSFER, A::TRANSFER_WRITE), (S::ALL_TRANSFER, A::TRANSFER_READ | A::TRANSFER_WRITE));
            }
            let mut i = 0;
            while i < copies.len() {
                let (from, to) = (copies[i].from, copies[i].to);
                let mut parts: Vec<vk::BufferCopy> = Vec::new();
                while i < copies.len() && (copies[i].from, copies[i].to) == (from, to) {
                    let c = &copies[i];
                    match parts.last_mut() {
                        Some(p) if p.src_offset + p.size == c.from_offset && p.dst_offset + p.size == c.to_offset => {
                            p.size += PAGE as u64;
                        }
                        _ => parts.push(vk::BufferCopy {
                            src_offset: c.from_offset,
                            dst_offset: c.to_offset,
                            size: PAGE as u64,
                        }),
                    }
                    i += 1;
                }
                d.cmd_copy_buffer(command, from, to, &parts);
            }
        }
        more(command);
        barrier(
            (S::ALL_COMMANDS, A::MEMORY_WRITE),
            (S::ALL_COMMANDS | S::HOST, A::MEMORY_READ | A::MEMORY_WRITE | A::HOST_READ | A::HOST_WRITE),
        );
        d.end_command_buffer(command)
    }
}

/// Makes the pages read-only and ours at every address that shows them,
/// unless something speaks against it.
fn arm(ids: &[u32], now: u32) -> Vec<(Vec<Face>, Home)> {
    let mut armed = Vec::new();
    // One that comes later says so to `written`.
    let spans = writable_spans();
    let is_uav = |start: u64| {
        let next = spans.partition_point(|s| s.1 <= start);
        spans.get(next).is_some_and(|s| s.0 < start + PAGE as u64)
    };
    for part in ids.chunks(16) {
        crate::guest::core_textures::settled_but(beside_textures() && beside_textures_once(), |is_clear| {
            let table = TABLE.read().unwrap_or_else(|p| p.into_inner());
            let Some(table) = table.as_ref() else { return };
            for &id in part {
                let Some((area, index)) = page_of(id) else { continue };
                if !area.open.load(SeqCst) || area.pages[index].state.load(SeqCst) != 0 {
                    continue;
                }
                let placed = place(table, area, area.start(index)).and_then(|(home, region)| {
                    let faces = faces(table, area, index, &home, region)?;
                    if faces.iter().any(|f| is_uav(f.start() as u64)) {
                        return Err(No::Uav);
                    }
                    if faces.iter().any(|f| !is_clear(f.start() as u64, (f.start() + PAGE) as u64)) {
                        return Err(No::Texture);
                    }
                    Ok((faces, home))
                });
                match placed {
                    Err(why) => refuse(area, index, why, if matches!(why, No::Alias | No::Far | No::Uav) { 256 } else { 64 }),
                    Ok((faces, home)) if !faces[0].shows(&home) => {
                        drop((faces, home));
                        refuse(area, index, No::Elsewhere, 16);
                    }
                    Ok((faces, home)) => match arm_faces(&faces, &home, now, false) {
                        Ok(()) => armed.push((faces, home)),
                        Err(why) => refuse(area, index, why, 64),
                    },
                }
            }
        });
    }
    armed
}

fn arm_faces(faces: &[Face], home: &Home, now: u32, own: bool) -> Result<(), No> {
    let first = OURS | ARMED | GUARDING | if own { OWN | own::TRIAL } else { 0 };
    // Before they are ours: who opens one reads it. Only this thread takes pages.
    for face in faces {
        if face.page().state.load(SeqCst) != 0 {
            return Err(No::Written);
        }
        let closed = if own { 0 } else { closed_parts(face.start()).ok_or(No::Protection)? };
        if closed != 0 && closed != u16::MAX && !beside_textures_once() {
            return Err(No::Protection);
        }
        face.page().closed.store(closed, SeqCst);
    }
    let free = |f: &&Face| f.page().state.compare_exchange(0, first, SeqCst, SeqCst).is_ok();
    let taken = faces.iter().take_while(free).count();
    for (i, face) in faces[..taken].iter().enumerate() {
        face.area.ours.fetch_add(1, SeqCst);
        OURS_ALL.fetch_add(1, SeqCst);
        if faces.len() > 1 {
            let next = &faces[(i + 1) % faces.len()];
            face.page().next.store(next.area.id(next.index) + 1, SeqCst);
        }
    }
    let mut guarded = 0;
    let no = if taken != faces.len() {
        Some(No::Written)
    } else {
        home.shown().hot.store(faces[0].area.id(faces[0].index) + 1, SeqCst);
        // With the fence in `written`: we see the write, or it sees us.
        fence(SeqCst);
        if !faces.iter().all(|f| if own { own::is_free(f, now) } else { is_quiet(f.area, f.index, now) }) {
            Some(No::Written)
        } else {
            guarded = faces.iter().take_while(|f| guard(f, own)).count();
            if guarded != faces.len() {
                Some(No::Protection)
            } else {
                // One that was opened again while we closed it.
                (!faces.iter().all(Face::is_armed)).then_some(No::Written)
            }
        }
    };
    let Some(no) = no else {
        for face in faces {
            face.page().state.fetch_and(!GUARDING, SeqCst);
            wake_state(&face.page().state);
        }
        return Ok(());
    };
    for (i, face) in faces[..taken].iter().enumerate() {
        let _ = face.page().state.fetch_update(SeqCst, SeqCst, |s| {
            (s & LEAVING == 0).then_some(s & !ARMED | LEAVING)
        });
        if i < guarded && face.page().state.load(SeqCst) & KEPT == 0 {
            open_page(face.start(), face.page());
        }
        if !own {
            face.page().state.fetch_and(!GUARDING, SeqCst);
            wake_state(&face.page().state);
        }
    }
    if taken == faces.len() {
        home.shown().hot.store(0, SeqCst);
    }
    for face in &faces[..taken] {
        if own {
            // In one step: once it is not `GUARDING` any more, a touch of the
            // CPU would take it back as well, and it would count twice.
            face.page().slot.store(0, SeqCst);
            face.page().next.store(0, SeqCst);
            face.page().state.store(0, SeqCst);
            wake_state(&face.page().state);
            gone(face.area);
        } else {
            settle(face.area, face.index);
        }
    }
    Err(no)
}

/// Read-only, if the whole page is plain writable memory now, or if the
/// title has it read-only itself. `own`: no access, only from the first.
fn guard(face: &Face, own: bool) -> bool {
    let start = face.start();
    if !own {
        // As it was a moment ago, or somebody came between.
        return match closed_parts(start) {
            now if now != Some(face.page().closed.load(SeqCst)) => false,
            Some(u16::MAX) => {
                face.page().state.fetch_or(KEPT, SeqCst);
                true
            }
            _ => protect(start, PAGE_READONLY).is_some(),
        };
    }
    let mut info = MEMORY_BASIC_INFORMATION::default();
    // SAFETY: a query, whatever is there.
    let got = unsafe { VirtualQuery(start as *const _, &mut info, size_of_val(&info)) };
    if got == 0 || info.State != MEM_COMMIT || info.BaseAddress as usize + info.RegionSize < start + PAGE {
        return false;
    }
    info.Protect == PAGE_READWRITE && protect(start, PAGE_NOACCESS).is_some()
}

#[cfg(test)]
#[path = "core_hot_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "core_own_tests.rs"]
mod own_tests;
