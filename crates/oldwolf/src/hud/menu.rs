//! The menu, drawn inside the HUD's single instanced-quad draw (no new pass).
//! Num 0 or F1 opens and closes it, the arrows move and change, Tab turns the
//! page. Keys count only while the game window is in front, and while the menu
//! is open its keys do not reach the title.
//!
//! Pages: QUALITY (how far things are drawn, how many people and cars; every
//! row starts at what the console does, and three presets set them all),
//! STATUS (what holds the frame back, in one sentence), DEVELOPER (every live
//! switch, skip groups, presets; F2 runs the built-in A/B on the selected
//! switch, F5 logs a mark). After a change the frame time before and after it
//! is shown.
//!
//! Turkish on a Turkish Windows, English elsewhere; the last row of QUALITY
//! changes it.
//!
//! Cost rules: closed with no toast = 0 quads and one atomic load per frame.
//! Text goes through stack lines, so drawing allocates nothing per frame.

use std::{
    fmt::{self, Write as _},
    sync::{
        Mutex, OnceLock,
        atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed},
    },
    time::Duration,
};

use super::{
    BD_GPU, COL_AMBER, COL_BG, COL_BG_WELL, COL_GOLD, COL_GOLD_DIM, COL_GOLD_LINE,
    COL_GREEN, COL_LABEL, COL_MUTED, COL_RED, COL_SHADOW, COL_TEXT, FrameBreakdownMs, GetAsyncKeyState,
    HudSnapshot, QuadWriter, font, font::Face, fps_color, rgba, uptime_ms,
};
use crate::direct::skip;
use crate::frame_gen::{self, State};
use crate::live::{self, DEFS, Id, Kind, Source};
use crate::title_look;

const VK_TAB: i32 = 0x09;
const VK_RETURN: i32 = 0x0D;
const VK_LEFT: i32 = 0x25;
const VK_UP: i32 = 0x26;
const VK_RIGHT: i32 = 0x27;
const VK_DOWN: i32 = 0x28;
const VK_NUMPAD0: i32 = 0x60;
const VK_F1: i32 = 0x70;
const VK_F2: i32 = 0x71;
const VK_F5: i32 = 0x74;

/// Bit order of the pressed mask. Only the first two are read while closed.
/// `gameinput::taken_by_menu` keeps the same keys from the title.
const KEYS: [i32; 10] = [
    VK_NUMPAD0, VK_F1, VK_UP, VK_DOWN, VK_LEFT, VK_RIGHT, VK_RETURN, VK_TAB, VK_F2, VK_F5,
];
pub(crate) const K_TOGGLE: u32 = 0b11;
pub(crate) const K_UP: u32 = 1 << 2;
pub(crate) const K_DOWN: u32 = 1 << 3;
pub(crate) const K_LEFT: u32 = 1 << 4;
pub(crate) const K_RIGHT: u32 = 1 << 5;
pub(crate) const K_ENTER: u32 = 1 << 6;
pub(crate) const K_TAB: u32 = 1 << 7;
pub(crate) const K_AB: u32 = 1 << 8;
pub(crate) const K_MARK: u32 = 1 << 9;
/// Keys that repeat while held.
const K_REPEAT: u32 = K_UP | K_DOWN | K_LEFT | K_RIGHT;
const REPEAT_AFTER_MS: u64 = 400;
const REPEAT_EVERY_MS: u64 = 90;

/// Built-in A/B: flip every 10 s; `live` skips the first 2 s after a flip.
pub(crate) const AB_PERIOD: Duration = Duration::from_secs(10);
const TOAST_MS: u64 = 2000;

const COL_SEL: u32 = rgba(245, 197, 66, 44);
const COL_STEP_OFF: u32 = rgba(71, 85, 105, 200);
const COL_ROW: u32 = rgba(255, 255, 255, 8);

static OPEN: AtomicBool = AtomicBool::new(false);
static KEY_DOWN: AtomicU32 = AtomicU32::new(0);
/// Uptime (ms) of the next repeat of a held key.
static REPEAT_AT: AtomicU64 = AtomicU64::new(0);
static PAGE: AtomicU8 = AtomicU8::new(0);
static CURSOR: AtomicUsize = AtomicUsize::new(0);
static PRESETS: Mutex<Vec<String>> = Mutex::new(Vec::new());

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Page {
    Quality,
    Status,
    Developer,
}

const PAGES: [Page; 3] = [Page::Quality, Page::Status, Page::Developer];
const PAGE_NAMES: [Words; 3] =
    [w("KALİTE", "QUALITY"), w("DURUM", "STATUS"), w("GELİŞTİRİCİ", "DEVELOPER")];

// ---- Languages ----

/// The same words in both languages.
#[derive(Clone, Copy)]
struct Words {
    tr: &'static str,
    en: &'static str,
}

const fn w(tr: &'static str, en: &'static str) -> Words {
    Words { tr, en }
}

impl Words {
    fn get(self) -> &'static str {
        if turkish() { self.tr } else { self.en }
    }
}

pub(crate) fn turkish() -> bool {
    static WINDOWS: OnceLock<bool> = OnceLock::new();
    match live::int(Id::MenuLanguage) {
        1 => true,
        2 => false,
        // SAFETY: a plain query; the low ten bits are the language.
        _ => *WINDOWS.get_or_init(|| unsafe { GetUserDefaultUILanguage() } & 0x3FF == 0x1F),
    }
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetUserDefaultUILanguage() -> u16;
}

// ---- The QUALITY page ----

/// One row: a value of the title, in the steps the menu goes through.
struct Look {
    id: Id,
    name: Words,
    what: Words,
    steps: &'static [i64],
    /// What the presets Potato and Balanced set.
    potato: i64,
    balanced: i64,
}

const FAR: &[i64] = &[10, 25, 50, 75, 100, 150, 200];
const LEVEL: &[i64] = &[-1, 0, 1, 2, 3];

static LOOKS: [Look; 15] = [
    Look { id: Id::LookObjects, steps: FAR, potato: 10, balanced: 50,
        name: w("Nesne uzaklığı", "Object distance"),
        what: w("Eşyalar, binalar ve küçük ayrıntılar ne kadar uzaktan çizilsin. Düşük = hızlı.",
            "How far objects and small details are drawn. Lower = faster.") },
    Look { id: Id::LookTrees, steps: FAR, potato: 10, balanced: 50,
        name: w("Ağaç uzaklığı", "Tree distance"),
        what: w("Ağaçlar ve sokak eşyaları ne kadar uzaktan çizilsin. Nesne uzaklığının üstüne eklenir.",
            "How far trees and street props are drawn, on top of object distance.") },
    Look { id: Id::LookTreeLevel, steps: LEVEL, potato: 0, balanced: 1,
        name: w("Ağaç kalitesi", "Tree quality"),
        what: w("Ağaçların ayrıntısı ve uzaktaki yassı kopyaları.",
            "Detail of trees and of their flat stand-ins far away.") },
    Look { id: Id::LookVehicles, steps: FAR, potato: 10, balanced: 50,
        name: w("Araç uzaklığı", "Vehicle distance"),
        what: w("Arabalar ne kadar uzaktan görünsün. Düşükse daha yakında belirirler.",
            "How far cars show. Lower = they appear closer to you.") },
    Look { id: Id::LookSkyline, steps: &[0, 5, 25, 50, 100, 200], potato: 0, balanced: 50,
        name: w("Uzak şehir", "Far city"),
        what: w("Ufuktaki şehir silüeti. %0 = uzak binalar hiç çizilmez.",
            "The city outline on the horizon. 0% = no far buildings.") },
    Look { id: Id::LookSmall, steps: &[50, 100, 150, 200, 300, 500], potato: 500, balanced: 150,
        name: w("Küçükleri gizleme", "Hide small things"),
        what: w("Uzaktaki küçük eşyaları çizmez. Yüksek = daha çok şey gizlenir, daha hızlı.",
            "Leaves out small things far away. Higher = more is hidden, faster.") },
    Look { id: Id::LookLights, steps: &[10, 25, 50, 75, 100, 150, 200], potato: 10, balanced: 50,
        name: w("Işık uzaklığı", "Light distance"),
        what: w("Sokak lambaları ve araba farları ne kadar uzaktan yansın.",
            "How far street lamps and car lights shine.") },
    Look { id: Id::LookDetailLevel, steps: LEVEL, potato: 0, balanced: -1,
        name: w("Zemin, su, yansıma", "Ground, water, reflections"),
        what: w("Yolun, suyun ve yansımaların ayrıntısı.",
            "Detail of the ground, the water and reflections.") },
    Look { id: Id::LookCrowd, steps: &[0, 25, 50, 75, 100, 125, 150], potato: 25, balanced: 75,
        name: w("Kalabalık", "Crowd"),
        what: w("Sokakta kaç kişi olsun. Yeni gelenlerde etkili olur, birkaç saniye sürer.",
            "How many people walk around. Takes a few seconds to show.") },
    Look { id: Id::LookTraffic, steps: &[0, 25, 50, 75, 100, 125, 150], potato: 25, balanced: 75,
        name: w("Trafik", "Traffic"),
        what: w("Yolda ve park yerlerinde kaç araba olsun. Birkaç saniye sürer.",
            "How many cars drive and park. Takes a few seconds to show.") },
    Look { id: Id::LookAmbient, steps: &[0, 5, 10, 20, 30, 60, 80, 100, 130, 160, 200, 300], potato: 5, balanced: 5,
        name: w("Gölgedeki ışık", "Light in shadows"),
        what: w("Gölgelerin ve iç mekanların aydınlığı. Hızı değiştirmez.",
            "How bright shadows and rooms are. No effect on speed.") },
    Look { id: Id::WhiteBalance, steps: &[0, 1], potato: 1, balanced: 1,
        name: w("Otomatik renk dengesi", "Auto white balance"),
        what: w("Oyun, resmin rengini ortamdaki ışığa göre düzeltir. Resim fazla sarıysa kapat.",
            "The game fits its colours to the light around you. Turn it off if the picture is too yellow.") },
    Look { id: Id::RenderScale, steps: &[20, 33, 50, 0, 75, 100], potato: 0, balanced: 0,
        name: w("İç çözünürlük", "Render resolution"),
        what: w("Düşük = hızlı ama bulanık. Oyunu yeniden açınca geçerli olur.",
            "Lower = faster, less sharp. Counts from the next start of the game.") },
    Look { id: Id::Upscaler, steps: &[0, 1], potato: 0, balanced: 0,
        name: w("Büyütme", "Upscaler"),
        what: w("Resmi ekrana büyüten yöntem. Oyunu yeniden açınca geçerli olur.",
            "What scales the picture up. Counts from the next start of the game.") },
    Look { id: Id::FrameGen, steps: &[0, 2], potato: 0, balanced: 0,
        name: w("Ara kare üretimi", "Frame generation"),
        what: w("Her iki kare arasına bir tane üretir. İkinci ekran kartı varsa onda, yoksa oyunun kartında.",
            "Makes a picture between each two. On a second graphics card if there is one, else on the game's.") },
];

const PRESET_NAMES: [Words; 3] =
    [w("Potato", "Potato"), w("Dengeli", "Balanced"), w("Konsol", "Console")];
const CUSTOM: Words = w("Özel", "Custom");

/// Rows of QUALITY: the preset, the values, the language.
const QUALITY_ROWS: usize = LOOKS.len() + 2;

/// Whether `id` is a value of the QUALITY page: what a player picks.
pub(crate) fn on_quality_page(id: Id) -> bool {
    id == Id::MenuLanguage || LOOKS.iter().any(|l| l.id == id)
}

impl Look {
    fn of_preset(&self, preset: usize) -> i64 {
        match preset {
            0 => self.potato,
            1 => self.balanced,
            _ => live::default_value(self.id),
        }
    }

    /// Whether the row does something in this run.
    fn works(&self) -> bool {
        match self.id {
            Id::LookAmbient | Id::FrameGen => true,
            Id::RenderScale => title_look::scale_works(),
            Id::WhiteBalance => title_look::white::active(),
            Id::Upscaler => title_look::scale_works() && title_look::fsr_fits(),
            _ => title_look::active(),
        }
    }
}

/// The step nearest to `v`.
fn nearest(steps: &[i64], v: i64) -> usize {
    (0..steps.len()).min_by_key(|&i| (steps[i] - v).abs()).unwrap_or(0)
}

/// The preset all rows are at.
fn preset() -> Option<usize> {
    (0..PRESET_NAMES.len()).rev().find(|&p| LOOKS.iter().all(|l| live::int(l.id) == l.of_preset(p)))
}

fn look_value(line: &mut Line, look: &Look, v: i64) {
    const LEVELS: [Words; 4] =
        [w("Düşük", "Low"), w("Orta", "Medium"), w("Yüksek", "High"), w("Ultra", "Ultra")];
    line.clear();
    let _ = if look.steps == LEVEL {
        line.write_str(usize::try_from(v).ok().and_then(|v| LEVELS.get(v)).unwrap_or(&PRESET_NAMES[2]).get())
    } else if look.id == Id::RenderScale && v == 0 {
        line.write_str(PRESET_NAMES[2].get())
    } else if look.id == Id::WhiteBalance {
        line.write_str(if v == 0 { w2("Kapalı", "Off") } else { w2("Oyununki", "The game's") })
    } else if look.id == Id::Upscaler {
        line.write_str(if v == 0 { w2("Oyununki", "The game's") } else { "FSR 3" })
    } else if look.id == Id::FrameGen {
        line.write_str(if v == 0 { w2("Kapalı", "Off") } else { "2x" })
    } else {
        return percent(line, v as f32);
    };
}

/// %50 in Turkish, 50% in English.
fn percent(line: &mut Line, v: f32) {
    line.clear();
    let _ = if turkish() { write!(line, "%{v:.0}") } else { write!(line, "{v:.0}%") };
}

fn change_look(row: usize, dir: i64) {
    let mut v = Line::new();
    if row == 0 {
        let next = match preset() {
            Some(p) => (p as i64 + dir).clamp(0, 2) as usize,
            None if dir < 0 => 0,
            None => 2,
        };
        for look in &LOOKS {
            let _ = live::request(look.id, look.of_preset(next), Source::Menu);
        }
        note_change(PRESET_NAMES[next], None);
        toast(COL_GOLD, format_args!("{}", PRESET_NAMES[next].get()));
    } else if let Some(look) = LOOKS.get(row - 1) {
        if !look.works() {
            toast(COL_AMBER, format_args!("{}", OFF_THIS_RUN.get()));
            return;
        }
        let now = live::int(look.id);
        let at = nearest(look.steps, now) as i64;
        let next = look.steps[(at + dir).clamp(0, look.steps.len() as i64 - 1) as usize];
        if look.id == Id::RenderScale && !title_look::scale_fits(next) {
            toast(COL_AMBER, format_args!("{}", NO_ROOM.get()));
        } else if next != now {
            let _ = live::request(look.id, next, Source::Menu);
            look_value(&mut v, look, next);
            note_change(look.name, Some(v));
        }
    } else {
        let _ = live::request(Id::MenuLanguage, if turkish() { 2 } else { 1 }, Source::Menu);
    }
}

const OFF_THIS_RUN: Words =
    w("Bu açılışta kapalı (OLDWOLF_QUALITY_MENU=1 ile açılır).", "Off in this run (start with OLDWOLF_QUALITY_MENU=1).");

/// Where the made pictures come from, once it is on.
fn frame_gen_note() -> Option<Words> {
    Some(match frame_gen::state() {
        State::Off => return None,
        State::Starting => w("Hazırlanıyor...", "Getting ready..."),
        State::SecondCard => w("Çalışıyor, ikinci ekran kartında.", "Running on the second graphics card."),
        State::TitleCard => w("Çalışıyor. İkinci ekran kartı yok ya da kapalı, oyunun kartında üretiliyor.",
            "Running. No second graphics card is there or on, so the game's makes them."),
        State::Failed => w("Açılamadı, sebebi günlükte (oldwolf frame gen).", "Could not start, the log says why (oldwolf frame gen)."),
    })
}

const NO_ROOM: Words =
    w("Bu açılışta yeri yok (VICTORY_RENDER_ROOM=1 ile açılır).", "No room for it in this run (start with VICTORY_RENDER_ROOM=1).");

// ---- What the last change did ----

struct Change {
    name: Words,
    value: Option<Line>,
    before: f32,
    at_ms: u64,
    after: f32,
}

static CHANGE: Mutex<Option<Change>> = Mutex::new(None);
/// The title takes new values at its next settings round, and what is far
/// away goes or comes over a few seconds.
const SETTLE_MS: u64 = 6000;

fn note_change(name: Words, value: Option<Line>) {
    let wall = STATS.lock().unwrap_or_else(|e| e.into_inner()).avg[W_WALL];
    let now = uptime_ms();
    let mut c = CHANGE.lock().unwrap_or_else(|e| e.into_inner());
    // Several presses in a row are one change.
    let before = match &*c {
        Some(c) if c.after == 0.0 && now < c.at_ms + SETTLE_MS => c.before,
        _ => wall,
    };
    *c = Some(Change { name, value, before, at_ms: now, after: 0.0 });
}

// ---- Switch names, groups and help ----

const GROUP_NAMES: [&str; 8] =
    ["WAITS", "DISCOVERY / COPIES", "GPU BARRIERS", "BATCHING", "DIAGNOSTICS", "SKIP GROUPS", "PRESETS", "QUALITY"];
const G_WAITS: u8 = 0;
const G_DISC: u8 = 1;
const G_BARRIERS: u8 = 2;
const G_BATCH: u8 = 3;
const G_DIAG: u8 = 4;
const G_SKIP: u8 = 5;
const G_PRESETS: u8 = 6;
const G_LOOK: u8 = 7;
const COLLAPSED_DEFAULT: u8 = 0xFF;
static COLLAPSED: AtomicU8 = AtomicU8::new(COLLAPSED_DEFAULT);

pub(crate) struct Meta {
    pub(crate) id: Id,
    pub(crate) label: &'static str,
    group: u8,
    what: &'static str,
    risk: &'static str,
}

const fn m(id: Id, label: &'static str, group: u8, what: &'static str, risk: &'static str) -> Meta {
    Meta { id, label, group, what, risk }
}

/// Display order. Every `live::DEFS` entry appears exactly once (tested).
pub(crate) static META: [Meta; live::COUNT] = [
    m(Id::FoldDeltaGather, "Skip copy-gather wait", G_WAITS,
        "Pack changed tiles in the batch, no gather submit.", "Wrong tiles if the room overflows."),
    m(Id::SameCopyNoDrain, "Same-copy no wait", G_WAITS,
        "No drain when a copy reads only its own writes.", "Old data if wrong. Base for the next 3."),
    m(Id::SameCopyWaw, "Overwrite own copy no wait", G_WAITS,
        "No drain when a copy rewrites only its own bytes.", "Needs Same-copy no wait. Torn data."),
    m(Id::InPlaceNoDrain, "In-place no wait", G_WAITS,
        "No drain for in-place use after GPU-only writes.", "Needs Same-copy no wait. Old-frame ghosting."),
    m(Id::GpuReadNoDrain, "GPU-read no wait", G_WAITS,
        "No drain for GPU reads its own copy covers.", "Needs Same-copy no wait. Wrong textures."),
    m(Id::CoalesceMetWaits, "Merge met waits", G_WAITS, "Merge waits that are already met.", "Low."),
    m(Id::ReleaseLocksOnWait, "Free locks while waiting", G_WAITS,
        "Drop descriptor and XMem locks across waits.", "Hang if a lock is needed while waiting."),
    m(Id::ReachableLabelProducers, "Reachable label producers", G_WAITS,
        "Push only label producers a waiter can reach.", "Longer waits if a producer is missed."),
    m(Id::FastDiscovery, "Fast discovery", G_DISC,
        "One cached lookup per warm descriptor.", "Device lost if the cache is wrong."),
    m(Id::RootResolveCache, "Root address cache", G_DISC,
        "Cache the root address lookups per draw.", "Wrong buffers if a root moves."),
    m(Id::CopyCheckMemo, "Copy lookup memo", G_DISC,
        "Remember copy-backing lookups.", "Old copy data if the memo goes stale."),
    m(Id::DeferGpuOnlyReadback, "Defer GPU-only readback", G_DISC,
        "Read GPU-only scratch back later.", "Stale CPU view if wrong."),
    m(Id::CoreScratch, "Core: unmap to scratch", G_DISC,
        "Pages the game unmaps read scratch on the GPU.", "Off: GPU may read freed pages."),
    m(Id::CoreHostBarrier, "Core: host barrier", G_DISC,
        "GPU writes reach the CPU before a batch ends.", "Off: CPU may read stale GPU writes."),
    m(Id::CoreRebindWait, "Core: rebind waits GPU", G_DISC,
        "Rebinds wait for all earlier GPU work.", "On: may stall behind label waits."),
    m(Id::CoreNullPages, "Core: null unmapped pages", G_DISC,
        "Pages with no view read 0, writes dropped.", "New regions only; off: shared scratch."),
    m(Id::CoreZeroPages, "Core: zeros behind them", G_DISC,
        "Pages with no view hold zeros, not nothing.", "Off: shaders may read garbage there."),
    m(Id::PreciseShaderBarriers, "Precise shader barriers", G_BARRIERS,
        "Barriers only after shaders that write memory.", "Device lost if wrong."),
    m(Id::FoldUavBarriers, "Fold UAV barriers", G_BARRIERS,
        "Merge back-to-back UAV barriers.", "Flicker if two writes race."),
    m(Id::NarrowBarriers, "Narrow title barriers", G_BARRIERS,
        "Scope title barriers to what they name.", "Off: every title barrier drains the whole card."),
    m(Id::Core2TitleSync, "Core 2: title waits only", G_BARRIERS,
        "The GPU waits only where the title asks.", "Flicker if the title relied on more."),
    m(Id::Core2Stores, "Core 2: title stores 0-4", G_BARRIERS,
        "0 GPU, 1 +cut, 2 +empty GPU, 3 CPU, 4 value only.", "4: two pictures in turn."),
    m(Id::Core2FrameStop, "Core 2: one frame at a time", G_BARRIERS,
        "A frame is off the GPU before the next begins.", "Slow. For finding faults."),
    m(Id::Core2RecordLate, "Core 2: record late", G_BARRIERS,
        "Record commands when their queue gets there.", "Slow. For finding faults."),
    m(Id::Core2PlainImages, "Core 2: plain image lookup", G_BARRIERS,
        "Every command looks its images up itself.", "Slow. For finding faults."),
    m(Id::Core2MarkReadbacks, "Core 2: textures from copies", G_BARRIERS,
        "Made again when the GPU copied into them.", "Off brings old frames back."),
    m(Id::Core2ShaderFeeds, "Core 2: textures from shaders", G_BARRIERS,
        "The same for memory shaders may write.", "For finding faults."),
    m(Id::Core2CutFirst, "Core 2: cut before lookup", G_BATCH,
        "Each command's descriptors looked up once.", "Off: again at every store."),
    m(Id::Core2FastSlots, "Core 2: fast descriptors", G_BATCH,
        "Neighbours share one memory lookup.", "Off: one lookup each."),
    m(Id::Core2SlotLane, "Core 2: constants short way", G_BATCH,
        "1 written at once, 2 only compared, 0 off.", "Needs fast descriptors. 2 is slow."),
    m(Id::Core2BufferLane, "Core 2: buffers short way", G_BATCH,
        "1 looked up once a frame, 2 only compared, 0 off.", "Needs fast descriptors. 2 is slow."),
    m(Id::MeshPrepShort, "Core 2: mesh draws short way", G_BATCH,
        "Recorders do not wait for each other.", "Off: all in one queue."),
    m(Id::PollNap, "Sleep while the card works", G_WAITS,
        "Half a millisecond between looks.", "Off: a core spins."),
    m(Id::Core2SlotPages, "Core 2: slots by pages", G_BATCH,
        "A table's slots are found together.", "Off: one by one."),
    m(Id::Core2SpanFirst, "Core 2: memory in one walk", G_BATCH,
        "The buffer comes with its neighbourhood.", "Off: two walks."),
    m(Id::Core2ViewLists, "Core 2: short view lists", G_BATCH,
        "Slots of a texture are not sorted each time.", "Off: sorted and made anew."),
    m(Id::Core2SpanKeep, "Core 2: memory kept in mind", G_BATCH,
        "The next part of a frame starts with it.", "Off: found again each time."),
    m(Id::MeshCacheMib, "Mesh lists in VRAM, MiB", G_BATCH,
        "More: fewer made again. 0: 128, the old way.", "Takes room from textures."),
    m(Id::Core2TablesOnce, "Core 2: new textures together", G_BATCH,
        "Recorders stop once for all of them.", "Off: twice for each one."),
    m(Id::TextureRoom, "Textures fill their blocks", G_BATCH,
        "Thrown out only when the blocks are full.", "Off: also with blocks half empty."),
    m(Id::Core2ImagesAhead, "Textures made ahead, MiB", G_BATCH,
        "Ready before the card samples them, not black.", "Takes VRAM for some it never samples."),
    m(Id::Core2RecordFirst, "Core 2: recorders go first", G_BATCH,
        "Ahead of loading when all cores are busy.", "The game's own threads may wait more."),
    m(Id::TextureKeep, "Textures: only what lacks goes", G_BATCH,
        "Longest unused first, unseen ones before.", "Off: big bites, any order."),
    m(Id::TextureFresh, "Textures: new bytes before use", G_BATCH,
        "No picture of what was there before.", "Off: renewed a frame or two late."),
    m(Id::Core2AheadNewest, "Made ahead: newest first", G_BATCH,
        "The oldest unused makes room for the next.", "Off: waits in line, stops when full."),
    m(Id::Core2SeenFirst, "Textures on screen first", G_BATCH,
        "What is seen passes what is made ahead.", "Off: one line for both."),
    m(Id::Core2LineItems, "Textures per 33 ms", G_BATCH,
        "How many get their picture at once.", "64: a new view stays black longer."),
    m(Id::TextureTails, "Small mips instead of black", G_BATCH,
        "Blurred until the texture is there.", "Off: black until it is there."),
    m(Id::Core2FlushPending, "Submit without the tables", G_BATCH,
        "Taken only when something is left.", "Off: waits for all recorders."),
    m(Id::TextureHeal, "Heal black textures", G_BATCH,
        "Failed or late texture copies are tried again.", "A little more CPU while moving."),
    m(Id::TextureWritten, "New picture at once", G_BATCH,
        "Loaded bytes are copied before they are shown.", "Off: the picture of before for 2-3 frames."),
    m(Id::TextureAtSegment, "New picture, asked each time", G_BATCH,
        "Needs the row above. No single wrong frames.", "Off: asked every 10 ms."),
    m(Id::TextureOwnWrites, "Copy textures for own bytes", G_BATCH,
        "Fewer copies while driving.", "Off: neighbours are copied too."),
    m(Id::SlotsFar, "Texture slots kept up to date", G_BATCH,
        "No wrong texture when turning.", "Off: wrong for 2-3 frames."),
    m(Id::SlotsHold, "Old texture until new is ready", G_BATCH,
        "No single wrong frame.", "Off: one frame can be wrong."),
    m(Id::MissingSoft, "Missing texture is grey", G_BATCH,
        "Less eye-catching than black.", "Off: black."),
    m(Id::CopiesAside, "Copy textures on own thread", G_BATCH,
        "Needs the old-texture row on.", "Off: the card waits for it."),
    m(Id::TablesKept, "Cheaper texture copies", G_BATCH,
        "Alike textures share a small table.", "Off: each copy makes its own."),
    m(Id::CopiesTogether, "Texture copies side by side", G_BATCH,
        "The card does many at once.", "Off: one after another."),
    m(Id::ArmAside, "Watch textures from own thread", G_BATCH,
        "Less work on the busiest core.", "Off: that core does it."),
    m(Id::CardFed, "Never let the card run dry", G_BATCH,
        "Ready work goes to it at once.", "Off: in larger lots."),
    m(Id::OrderLight, "Texture work in small bits", G_BATCH,
        "Shorter stops while driving.", "Off: all at once."),
    m(Id::HangMarks, "Marks to name a hang", G_BATCH,
        "Needs the markers at the start.", "0: none. 1: every command."),
    m(Id::CopiesReady, "Prepare texture copies ahead", G_BATCH,
        "Less work on the busiest core.", "Off: that core does it."),
    m(Id::UnusedWait, "Unused textures wait", G_BATCH,
        "Copied once a shader uses them. 2 = all of them.", "0 = all at once while driving."),
    m(Id::CopyAgain, "Same bytes: no new copy", G_BATCH,
        "3 = left out. 1 and 2 count and check.", "0 = every texture is copied again."),
    m(Id::CopyUnused, "Unused textures: small first", G_BATCH,
        "The rest once a shader uses them. 2 = new ones too.", "0 = all of it at once."),
    m(Id::StagedTogether, "New textures: all recorders", G_BATCH,
        "They share the work.", "Off: one works, the others wait."),
    m(Id::CopiesByPlace, "Copies found by place", G_BATCH,
        "One sorted list.", "Off: all are walked."),
    m(Id::LoadsCounted, "Count what is loaded again", G_BATCH,
        "Said in the log.", "Off."),
    m(Id::TargetsKept, "Lists keep their targets", G_BATCH,
        "No lookup for a set used before.", "Off: looked up each time."),
    m(Id::WatchByBlock, "Look for textures by block", G_BATCH,
        "Lists of 64 KiB blocks.", "Off: a map for each length."),
    m(Id::SlotsInPlace, "Descriptors: kept in place", G_BATCH,
        "A cell for each.", "Off: maps behind locks."),
    m(Id::ListHolds, "Lists hold what draws use", G_BATCH,
        "Counted once a list.", "Off: by every draw, for every root."),
    m(Id::TitleLanes, "Title threads: own lanes", G_BATCH,
        "Each has its own line of the memory lock.", "Off: one for all."),
    m(Id::WatchAsksPages, "Watched pages: ask for few", G_BATCH,
        "Windows looks at just the texture's own.", "Off: at all of the kind behind them."),
    m(Id::TailsLookShort, "Small pictures: read less", G_BATCH,
        "Only their own bytes are looked at.", "Off: all in front of them as well."),
    m(Id::HeardOnce, "Loading textures: ask once", G_BATCH,
        "Again when a load has ended.", "Off: before every bit of work."),
    m(Id::TitleFirst, "Full processor: the game first", G_BATCH,
        "1 = our threads beside its jobs, 2 = behind.", "0 = ours go first."),
    m(Id::GreyResolves, "Rays: all they hit is grey", G_BATCH,
        "Needs our own trees.", "Off: hits stay empty."),
    m(Id::RaysHit, "Rays: they can hit", G_BATCH,
        "Needs our own trees.", "Off: every ray misses."),
    m(Id::Core2Recorders, "Threads that record", G_BATCH,
        "How many at a time.", "0 = 3, or as set at the start."),
    m(Id::EvictAside, "Throw textures out aside", G_BATCH,
        "On a thread of its own.", "Off: the card waits for it."),
    m(Id::TailsFirst, "Full card: small mips first", G_BATCH,
        "Sharp once a shader used it.", "Off: made ahead, most for nothing."),
    m(Id::BirthsSplit, "New images in parts", G_BATCH,
        "Their barriers go 256 to a call.", "Off: all of them in one call."),
    m(Id::TextureTailsOld, "Small mips, not the old one", G_BATCH,
        "Another texture in the same place: blurred.", "Off: the picture of before for a while."),
    m(Id::BatchIndirectGuard, "Indirect checks in one go", G_BATCH,
        "Checked together, dispatches overlap.", "Off: a wait before each."),
    m(Id::HotVram, "Geometry in VRAM", G_BATCH,
        "What the card reads each frame is copied there.", "Off: read over PCIe."),
    m(Id::HotVramBig, "Geometry in VRAM: big pools", G_BATCH,
        "Pools of 16 to 64 MiB move too, page by page.", "Off: only what is read in smaller pieces."),
    m(Id::HotVramTold, "Geometry in VRAM: told", G_BATCH,
        "Other page guards tell it when they open a page.", "Off: one missed write ends it."),
    m(Id::TargetsRest, "Unused targets make room", G_BATCH,
        "More geometry fits on the card.", "Off: they keep their place for ever."),
    m(Id::GroupDraws, "Draws side by side by program", G_BATCH,
        "Fewer changes of draw state on the card.", "2: equal depths may swap. 3: more of them."),
    m(Id::RangeFilter, "Root ranges: count before lock", G_BATCH,
        "Fewer locks for each draw.", "Off: every bucket locked."),
    m(Id::RangeLists, "Root ranges: sorted lists", G_BATCH,
        "Less processor time for each draw.", "Off: buckets for each size."),
    m(Id::DrawChecksOnce, "Draw size checks together", G_BATCH,
        "Fewer stops of the card.", "Off: two for each indirect draw."),
    m(Id::SideQueue, "Compute beside the draws", G_BATCH,
        "The title's compute queues get one of their own.", "0: all on one queue."),
    m(Id::HotVramRest, "Geometry in VRAM: tried again", G_BATCH,
        "A page the processor touched soon gets another chance.", "Off: it rests longer every time."),
    m(Id::SlotCarry, "Count copied descriptors", G_BATCH,
        "Only a count, for the log.", "Off: nothing is counted."),
    m(Id::Core2SlotMasks, "Descriptors asked for by page", G_BATCH,
        "Less work for the recorders.", "Off: asked one by one."),
    m(Id::HotVramSample, "Geometry VRAM: sampled reads", G_BATCH,
        "Less work for the recorders.", "Off: every read of every frame."),
    m(Id::Core2SlotsAhead, "Descriptors fetched ahead", G_BATCH,
        "Less waiting for the recorders. Try 8.", "0: each when it is its turn."),
    m(Id::SettleTogether, "New descriptors in one go", G_BATCH,
        "Less work before each segment.", "Off: in 64 parts."),
    m(Id::Core2SpanTable, "Core 2: 512 stretches known", G_BATCH,
        "Fewer searches for memory.", "Off: the last 32."),
    m(Id::UnpackFast, "City data: fast unpacking", G_BATCH,
        "Less processor time while you move.", "0: as before. 2: all ways, and compared. 3: our own zlib as well."),
    m(Id::PlainSlots, "Buffer views without objects", G_BATCH,
        "Less work for the game's own threads.", "Off: an object for each view."),
    m(Id::RangeCache, "Buffer lookups remembered", G_BATCH,
        "Less work for the game's own threads.", "Off: a search for each raw address."),
    m(Id::HotVramOwn, "Geometry in VRAM: card's own", G_BATCH,
        "What the card writes and reads itself stays there.", "Off: over PCIe, both ways."),
    m(Id::TitleDispatchArgs, "Dispatch sizes unchecked", G_BATCH,
        "The card reads them itself, no wait.", "Off: a check and a wait each."),
    m(Id::CoreTexIndex, "Texture watch kept", G_BATCH,
        "A texture made again keeps its place.", "Off: the whole table walked each time."),
    m(Id::MeshExpandBatch, "Mesh commands in one go", G_BATCH,
        "One dispatch makes the commands of a whole pass.", "Off: one dispatch per draw."),
    m(Id::MarksEvery, "Texture notes: one frame in", G_BATCH,
        "The card waits less before it reads textures.", "New textures get sharp later."),
    m(Id::MeshOrder, "Triangles in a good order", G_BATCH,
        "Meshlets a frame. The card works out fewer corners.", "0: the title's order. Thin pieces flicker."),
    m(Id::MeshCountLanes, "Mesh counts together", G_BATCH,
        "The card checks the sizes of a pass's mesh draws side by side.", "Missing or broken objects."),
    m(Id::ReplayBatch, "Ground pieces together", G_BATCH,
        "The ground of a pass is computed and drawn in one go.", "Holes in the ground."),
    m(Id::RootRangeEpoch, "Root addresses kept", G_BATCH,
        "Known until the title maps that address.", "Off: until it maps anything."),
    m(Id::AsyncRingDepth, "Submit ring depth", G_BATCH,
        "Submits in flight, 1 to 6. Lower: less latency.", "More waits when low."),
    m(Id::FoldHostWrites, "Host writes keep batch", G_BATCH,
        "Host writes do not end the batch.", "Off: more submits."),
    m(Id::WorldMeshDrawsPerSubmit, "Mesh draws per submit (world)", G_BATCH,
        "World mesh draws per submit, 0 = no limit.", "High: later yields, stutter."),
    m(Id::SmartMeshBudget, "Loading mesh budget", G_BATCH,
        "Mesh submit budget while loading.", "Off: long loading frames."),
    m(Id::SmartMeshMaxPerSubmit, "Mesh draws per submit (load)", G_BATCH,
        "Mesh draws per submit while loading.", "High: long loading frames."),
    m(Id::SmartMeshLightMax, "Light mesh draws per submit", G_BATCH,
        "Light mesh draws per submit, 0 = no limit.", "High: long frames."),
    m(Id::ComputeBarrierSrc, "Compute barrier sources", G_BATCH,
        "Leave graphics out of waits after compute and copies.", "Needs narrow barriers off."),
    m(Id::ComputeBindReuse, "Reuse compute bindings", G_BATCH,
        "Keep matching pipelines, sets and constant words.", "Check indirect effects and shadows."),
    m(Id::WaitDiag, "Wait cause split", G_DIAG,
        "Split waits by cause for the TIMING page.", "Small CPU cost."),
    m(Id::PassStats, "Pass split log", G_DIAG,
        "Log pass split reasons every 4096 passes.", "Log spam."),
    m(Id::Core2ReuseCount, "Core 2: count what repeats", G_DIAG,
        "Logs which commands and descriptors repeat.", "Slower while it is on."),
    m(Id::FrameUses, "Dump what each job uses", G_DIAG,
        "The next frame dump says what each job reads and writes.", "One very slow frame."),
    m(Id::HotVramFirst, "Hot pages before old textures", G_BATCH,
        "Old textures make room, not pages the card reads.", "Such a texture is loaded again."),
    m(Id::HotVramFloor, "Free memory hot pages leave", G_BATCH,
        "MiB kept free on the card; 0 is 320.", "Too little, and the driver runs out."),
    m(Id::TailsByCount, "Small mips: look by count", G_BATCH,
        "One read for each texture.", "Off: 7-11 ms of a processor."),
    m(Id::ColdList, "Keep the list of old textures", G_BATCH,
        "Sorted once in 16 frames.", "Off: in every frame."),
    m(Id::ImagePoolPack, "Old textures go block by block", G_BATCH,
        "Whole blocks come free.", "Off: holes in all of them."),
    m(Id::IdleTexturesMib, "MiB of idle textures kept", G_BATCH,
        "What is over goes; 0 keeps all.", "It is loaded again when seen."),
    m(Id::ReadsHere, "Read title bytes directly", G_BATCH,
        "Without the system.", "Off: a system call for each look."),
    m(Id::HolesBySize, "Find card memory by size", G_BATCH,
        "The smallest hole that fits.", "Off: a walk past all holes."),
    m(Id::DetileTables, "Keep texture layout tables", G_BATCH,
        "Once for each kind of texture.", "Off: again for every upload."),
    m(Id::Core2SpanRows, "Search known memory in rows", G_BATCH,
        "16 stretches at a time.", "Off: one by one."),
    m(Id::BindCounts, "Count mapped sections", G_BATCH,
        "A map looks at what it changes.", "Off: at all of the region."),
    m(Id::AheadDropsFailed, "Drop dead textures ahead", G_BATCH,
        "Their memory is gone already.", "Off: tried again every frame."),
    m(Id::Core2ViewKeys, "Slot lists from a table", G_BATCH,
        "No lock for each slot.", "Off: each slot is locked."),
    m(Id::Core2AheadAFrame, "Textures ahead a frame", G_BATCH,
        "Fewer uploads nobody needs.", "0: no limit."),
    m(Id::AheadRest, "Frames ahead ones rest", G_BATCH,
        "Fewer second uploads.", "0: again at once."),
    m(Id::ReadsByLine, "Read title bytes by line", G_BATCH,
        "Its memory is in no cache.", "Off: 16 bytes at a time."),
    m(Id::TailsRest, "Frames small pictures rest", G_BATCH,
        "Fewer fills while loading.", "0: at every write."),
    m(Id::PagesAfterUse, "Pages wait for last use only", G_BATCH,
        "New pages need no empty card.", "Behind all work."),
    m(Id::RampsFirst, "Tint colours before pictures", G_BATCH,
        "Fewer objects turn black.", "In line with all textures."),
    m(Id::WatchByLength, "Look for textures by length", G_BATCH,
        "Loading asks far fewer of them.", "As far as the longest reaches."),
    m(Id::BareFirst, "Textures without small copy", G_BATCH,
        "Made first: fewer turn black.", "In line with all textures."),
    m(Id::PlainTexels, "White screen cure (restart)", G_BATCH,
        "Brightness table is written right.", "Driver fault stays."),
    m(Id::TexSwap, "Own textures", G_LOOK,
        "A new number reads the list again.", "Only with OLDWOLF_SWAP_DIR set."),
    m(Id::FrameDump, "Write one frame's GPU work", G_DIAG,
        "A new number writes the next frame to a file.", "One slow frame."),
    m(Id::BlackDiag, "Log the black surfaces", G_DIAG,
        "A new number logs their next draws.", "Only with OLDWOLF_BLACK_DIAG set."),
    m(Id::TreeDiag, "Log the vanishing trees", G_DIAG,
        "A new number logs their next draws.", "Only with OLDWOLF_TREE_DIAG set."),
    m(Id::ValueDiag, "Save images of programs", G_DIAG,
        "A new number saves what the listed programs read and wrote.", "Only with OLDWOLF_VALUE_DIAG set."),
    m(Id::OctaDiag, "Log octa args and tree cull", G_DIAG,
        "A new number logs next 16 octa draws and 8 tree culls.", "Only with OLDWOLF_OCTA_DIAG set."),
    m(Id::PipeBreak, "Break pipeline state on switch", G_DIAG,
        "0 off, 1 neutral triangle, 2 no vertices, 3 cheap, 4 as 1, 5 also at the end of a pass.", "Small GPU cost per switch."),
    m(Id::LookObjects, "Object distance", G_LOOK, "In percent of the console's.", "Row of the QUALITY page."),
    m(Id::LookTrees, "Tree distance", G_LOOK, "In percent of the console's.", "Row of the QUALITY page."),
    m(Id::LookTreeLevel, "Tree quality", G_LOOK, "0 to 3; -1: the console's.", "Row of the QUALITY page."),
    m(Id::LookVehicles, "Vehicle distance", G_LOOK, "In percent of the console's.", "Row of the QUALITY page."),
    m(Id::LookSkyline, "Far city", G_LOOK, "In percent of the console's.", "Row of the QUALITY page."),
    m(Id::LookSmall, "Hide small things", G_LOOK, "In percent of the console's.", "Row of the QUALITY page."),
    m(Id::LookLights, "Light distance", G_LOOK, "In percent of the console's.", "Row of the QUALITY page."),
    m(Id::LookDetailLevel, "Ground, water, reflections", G_LOOK, "0 to 3; -1: the console's.", "Row of the QUALITY page."),
    m(Id::LookCrowd, "Crowd", G_LOOK, "In percent of the console's.", "Row of the QUALITY page."),
    m(Id::LookTraffic, "Traffic", G_LOOK, "In percent of the console's.", "Row of the QUALITY page."),
    m(Id::LookAmbient, "Light in shadows", G_LOOK, "In percent of what the run started with.", "Row of the QUALITY page."),
    m(Id::LookAmbientOutside, "Light in shadows, outdoors", G_LOOK, "In percent of the one indoors.", "0: indoors only."),
    m(Id::CsPack64, "Pack 32-thread compute to 64", G_BATCH,
        "Run two 32-thread groups per 64-lane wave for listed compute programs (.w64).", "Off: unchanged."),
    m(Id::CsPack64Proven, "Pack the 8 proven programs", G_BATCH,
        "Two groups of 32 in one wave, proven equal on the card.", "Off: one group a wave."),
    m(Id::HostWriteShort, "Short lock for loads", G_BATCH,
        "Loads of the title and texture work wait less for each other.", "Off: as before."),
    m(Id::MapShort, "Short lock for page changes", G_BATCH,
        "The title's page changes and our reads wait less for each other.", "0: as before. 3: all of it."),
    m(Id::WatchShared, "Watch shared pages", G_BATCH,
        "2: the card copies textures that share a page.", "1: same place only. 0: the processor copies."),
    m(Id::WatchTakes, "Textures leave the slow copy", G_BATCH,
        "The card copies them, not the processor.", "Off: once slow, always slow."),
    m(Id::KeyClean, "Draw states without leftovers", G_BATCH,
        "Fewer pipeline objects, faster start.", "Off: a new one for each leftover byte."),
    m(Id::Core2TablesGroup, "Core 2: slots once a group", G_BATCH,
        "The submit thread waits less for the recorders.", "Off: at every segment."),
    m(Id::RingMirror, "Constants in card memory", G_BATCH,
        "Shaders do not wait for the bus.", "0: off. 3: only compares."),
    m(Id::UnifiedPass, "Unified target render passes", G_BATCH,
        "One pass across mesh, draws and batches.", "Off: split on mesh kind or batch."),
    m(Id::TargetsWakeUsed, "Wake targets used by shaders", G_BATCH,
        "Keep active V4 compute targets in VRAM under TARGETS_REST.", "Off: V4-only targets may rest and spill to PCIe."),
    m(Id::CsPack64Auto, "Auto-pack 32-thread compute", G_BATCH,
        "1: safe SIMD/BroadcastFirst (no LDS). 2: all HalfWave+LDS. 0: off.", "Built in background; 0 reverts immediately."),
    m(Id::ElideRedundantSync, "Elide redundant barriers", G_BARRIERS,
        "Skip duplicate segment-start barriers and read-to-read transitions.", "Off: emit every title barrier."),
    m(Id::ClearBatch, "Batch consecutive color clears", G_BATCH,
        "Clear up to 8 same-size targets in one pass.", "Off: one render pass per clear."),
    m(Id::SegmentEndLight, "Light segment end/start sync", G_BARRIERS,
        "Drop unneeded L2->HOST flushes and EOP start timestamps per segment.", "Off: full HOST_READ flush every segment."),
    m(Id::HotInHoles, "Hot data between textures", G_BATCH,
        "MiB of texture block space left to textures; the rest holds hot data.", "0: that space stands empty."),
    m(Id::BindJoined, "Short page lists", G_BATCH,
        "Binds page runs together with their neighbours, so Windows has less to walk.", "Off: every run is a piece of its own."),
    m(Id::HotBlocks, "Hot data blocks", G_BATCH,
        "Blocks of 64 MiB for data the card reads often.", "16: at most 1 GiB."),
    m(Id::PagesByReader, "Pages wait only for readers", G_BATCH,
        "New memory goes at once where no work reads the old page.", "Off: such a page waits for all submitted work."),
    m(Id::BindClock, "Time page binds", G_BATCH,
        "Logs how long the card's side of a bind takes.", "For measuring only."),
    m(Id::HotOwnEvery, "Frames between exchanges", G_BATCH,
        "How often pages the card writes move into its memory.", "4: up to one exchange in 4 frames."),
    m(Id::HotOwnGroup, "Pages in one exchange", G_BATCH,
        "Pages wait for each other, so the card stands less often.", "64: that many at once, or after 144 frames. 0: no waiting."),
    m(Id::ReleasedKept, "Released pages stay a while", G_BATCH,
        "A page the title gave up goes when its place or memory is used again.", "Off: it is taken away at once."),
    m(Id::LoadsBehind, "Loads behind the game's jobs", G_BATCH,
        "1: loads share cores with the game's small jobs. 2: they come after.", "0: loads go first."),
    m(Id::ReleasedBeside, "Released pages go beside", G_BATCH,
        "Pages the game gave up are unbound where nothing waits for it.", "The card waits for these binds too."),
    m(Id::LongFrames, "Log long frames", G_BATCH,
        "Writes a line for each frame much longer than those before it.", "Only means are written."),
    m(Id::NewPagesBeside, "New pages go beside", G_BATCH,
        "New memory is bound while the card goes on working.", "The card stands for every such bind."),
    m(Id::HotRestGrows, "Geometry in VRAM: longer rests", G_BATCH,
        "What the processor keeps fetching back stays out longer.", "Off: tried again after 2,048 frames each time."),
    m(Id::HotBesideTextures, "Geometry in VRAM: by textures", G_BATCH,
        "Pages that hold a texture and geometry move into VRAM too.", "Off: cars are read over PCIe."),
    m(Id::FogStepsTogether, "Fog steps side by side", G_BATCH,
        "The 36 fog dispatches of a frame overlap on the card.", "Off: the card drains before each."),
    m(Id::SwapchainImages, "Pictures of the window", G_BATCH,
        "3: the next picture need not wait for the one on the screen.", "0: two."),
    m(Id::ReadPagesBeside, "Pages in use go beside", G_BATCH,
        "Other memory for a page comes as soon as nobody reads it.", "The card stands for every such bind."),
    m(Id::DepthScratch, "Reuse depth copy buffer", G_BATCH,
        "Stage depth UAV copies in one graphics queue buffer.", "Keeps 8 MiB until shutdown."),
    m(Id::DepthScratchTrace, "Time depth copies", G_DIAG,
        "Split depth work and log buffers in frame dumps.", "Named compute time covers only the final copy."),
    m(Id::CompactGuards, "Compact indirect guards", G_BATCH,
        "Size command slot memory to the indirect work.", "First use and growth allocate buffers."),
    m(Id::VramLedger, "Report VRAM breakdown", G_DIAG,
        "Log memory held by command slots and memory pools.", "Allocation sizes do not show physical residency."),
    m(Id::RayDiag, "Inspect ray hits", G_DIAG,
        "Change the number to log one frame of ray hits.", "GPU readback may slow that frame. Zero turns it off."),
    m(Id::GpuWritesKeepOwn, "GPU writes keep VRAM pages", G_BATCH,
        "Card writes leave card-owned VRAM pages in place instead of bringing them home.", "Off: order thread waits on host bring-back."),
    m(Id::OrderLockShort, "Short order and evict locks", G_BATCH,
        "Release the title memory lock between copies and evict cold textures in small batches.", "Off: locks are held across whole batches."),
    m(Id::OpusPriority, "Opus audio thread priority", G_BATCH,
        "0: time-critical, 1: highest, 2: above normal, 3: normal.", "Lower priority leaves more cores for the game."),
    m(Id::BesideReleaseBatch, "Batch beside page unbinds", G_BATCH,
        "Hold small released-page unbinds until 48 accumulate or 50 ms pass.", "Off: submit each small unbind batch right away."),
    m(Id::FastCoreWatch, "Fast core texture watch", G_BATCH,
        "Reuse core watch lookup per upload and skip physical re-indexing when mappings did not change.", "Off: re-probe and re-index on every detile."),
    m(Id::PrioritySafe, "Guard thread priorities", G_BATCH,
        "Keep the image thread at normal priority and cap load workers at below-normal.", "Prevents multi-second lock stalls when cores are full."),
    m(Id::AheadFirst, "Full-res textures first", G_BATCH,
        "Prioritize sampled and ahead full-res textures over blurry placeholder tail bursts.", "Off: hundreds of tails can delay full-res road textures."),
    m(Id::UnreadPagesBeside, "Unread pages go beside", G_BATCH,
        "Other memory for a page that nobody reads does not wait for the card.", "The card stands for every such bind."),
    m(Id::LoadReaders, "Loads: readers at once", G_BATCH,
        "How many of the loading threads work at once. The start decides how many there are (VICTORY_DSTORAGE_WORKERS).", "0: all of them, as before."),
    m(Id::FastDispatchPrep, "Fast dispatch prep", G_BATCH,
        "Direct table lookup and skip no-op native dispatch records.", "Off: linear search and push every dispatch."),
    m(Id::CopyStagingSlice, "Copy staging slices", G_DISC,
        "Sub-allocate mapped staging slices from pooled 4 MiB buffers.", "Off: new Vulkan buffer per old-path upload."),
    m(Id::TailWatchOnce, "Tail watch once", G_DISC,
        "Reuse full-range readability scan for tail ear and counter.", "Off: separate VirtualQuery scans for watch, tail, and ear."),
    m(Id::BindlessSendCoalesce, "Coalesce bindless writes", G_BATCH,
        "Merge adjacent descriptor updates into multi-count vkUpdateDescriptorSets calls with zero per-page heap allocation.", "Off: one WriteDescriptorSet per slot and a fresh Vec per page."),
    m(Id::SyncLaneFastFresh, "Fast unchanged slot sync", G_BATCH,
        "Keep the held native SlotPage lock across unchanged slots and hoist root epoch loads per stage.", "Off: unlock native page on every unchanged slot."),
    m(Id::UnreadPagesLifetime, "Unread page lifetime", G_BATCH,
        "Expire per-page address stamps after GPU work and 2 frames finish so streamed texture remaps can go beside.", "Off: address marks stay permanent for the whole run."),
    m(Id::GroupPageStamps, "Group page stamps", G_BATCH,
        "Update complete groups of 16 pages together when tracking GPU reads.", "Off updates pages individually. Earlier marks stay valid."),
    m(Id::ViewCursor, "Continue view lookups", G_BATCH,
        "Walk forward from the first view in a memory snapshot.", "Off searches twice for the same view."),
    m(Id::UnmapsLater, "Unmaps go later", G_BATCH,
        "Pages the game gives back are taken off the card a few frames later, without holding it.", "Off: at once, the card finishes everything first."),
    m(Id::LoadsKept, "Loads: kept unpacked", G_BATCH,
        "MiB of loaded data that stay in memory at most, for when the title asks again. Takes only what is free.", "0: read and unpacked every time."),
    m(Id::LoadsAdaptiveReserve, "Loads: adaptive reserve", G_BATCH,
        "With at least 24 GiB RAM, grow the cache gradually and aim to leave 2304 MiB free.", "Off or below 24 GiB, keep the original 3 GiB reserve."),
    m(Id::TinyCapture, "Capture one G-buffer job", G_DIAG,
        "Save one 0a2ea81c / 19acd330 draw, then switch off.", "Can stall while collecting up to 512 MiB."),
    m(Id::BindJoinZeros, "Join empty zero binds", G_BATCH,
        "Merge adjacent empty sparse pages up to the 16 MiB zero block and join contiguous beside_new binds.", "Off: each CORE_ZERO_PAGES unbind and beside_new piece stays separate."),
    m(Id::BesideMainOffload, "Offload main binds beside", G_BATCH,
        "1: move safe read-only card_owns host rebinds from main to beside queue.", "0: off (dry-count eligible binds only)."),
    m(Id::TargetsWakeAttachments, "Wake active attachments", G_BATCH,
        "Keep active RTV/DSV attachments awake so TARGETS_REST does not evict them.", "Off: cached AttachmentSlot resolves skip named/wake."),
    m(Id::SyncElideDisjoint, "Elide disjoint barriers", G_BARRIERS,
        "Skip trailing, clean, and strictly resource-disjoint intra-segment barriers.", "Off: keep all non-read-only barriers."),
    m(Id::GpuShaderCleanup, "Bit-exact SPIR-V cleanup", G_BATCH,
        "Promote scalar Function vars, CSE UnpackHalf2x16/AccessChain/descriptors, and direct_marks fallback.", "Off: compile raw SPIR-V as before."),
    m(Id::LoadsOnDisk, "Loads: unpacked on disk", G_BATCH,
        "What was unpacked once is read from the disk after that. Needs OLDWOLF_UNPACKED_GB at the start.", "Off: read and unpacked every time."),
    m(Id::GameFirst, "Game before other programs", G_WAITS,
        "When all cores are busy, Windows runs the game first.", "Off: equal turns with everything else that runs."),
    m(Id::ListSpares, "Command lists: room goes round", G_BATCH,
        "A new list takes the room of one that is done.", "Off: every list grows its own from nothing."),
    m(Id::GpuShaderOpt, "Card-proven shader opts", G_BATCH,
        "Live-switch RX 580 card-proven bit-exact occupancy winners (7dc3d9d5 13-fetch pack64).", "Off: run original shader pipelines."),
    m(Id::RenderScale, "Render resolution", G_LOOK, "In percent of the output. 0: the console's.", "Row of the QUALITY page."),
    m(Id::Core2PacedRecord, "Pace draw recording", G_BATCH,
        "Share long runs and start the GPU sooner. Give cores back to the game when two groups are queued.",
        "More render passes may increase GPU time."),
    m(Id::Core2LightSlots, "Light buffer slots", G_BATCH,
        "Recorders keep plain buffer views as two words, not as a counted object.",
        "2 also compares every slot, slow. Off: every slot is a full entry."),
    m(Id::Upscaler, "Upscaler", G_LOOK, "1: FSR 3.1. 0: the title's own.", "Row of the QUALITY page."),
    m(Id::ShaderNotice, "Shader notice", G_LOOK, "A line at the top while shaders or pipelines are made.", "None."),
    m(Id::FrameGen, "Frame generation", G_LOOK, "2: a made picture between each two. 0: off.", "Row of the QUALITY page."),
    m(Id::Core2DeferDraws, "Defer draw preparation", G_BATCH,
        "Capture thin draw state on title threads and fuse draw preparation with recorder discovery.",
        "Off: prepare Box<NativeDraw> on title threads."),
    m(Id::NativeDraws, "Native draws", G_BATCH,
        "Record draws with current bindings or inline root changes. Needs deferred draw preparation.",
        "0 off, 1 on, 2 compare and draw the original. Restart to change."),
    m(Id::AmbientMemory, "Light remembers directions", G_LOOK,
        "The light in shadows stays as the camera turns.",
        "Percent. 0: only from what is in the picture."),
    m(Id::LongestStep, "Longest game step", G_WAITS,
        "A frame that stood still counts as at most this many ms for the game.",
        "0: off. Too low: slow motion at low fps."),
    m(Id::SparksRoom, "Dust light, indoors", G_LOOK,
        "Most light of dust, percent of the room's light.", "0: not held. Low: dark smoke and sparks."),
    m(Id::SparksOpen, "Dust light, outdoors", G_LOOK,
        "Most light of dust, percent of the picture's light.", "0: not held. Low: dark smoke and sparks."),
    m(Id::MissedReflections, "Water mirrors the shore", G_LOOK,
        "Trees and houses in water and wet ground, not only the sky.",
        "Percent of the lost rays that are followed. 0: they get the sky."),
    m(Id::RoomReflections, "Floors mirror the room", G_LOOK,
        "Indoors a lost reflection gets the light of the room.", "Off: it gets the sky, and shop floors shine white."),
    m(Id::SmallAtOnce, "Small pictures at once", G_BATCH,
        "What is hidden is judged by the newest picture.", "Off: after a pause it comes 2 or 3 frames late."),
    m(Id::SkyRaysStop, "Leaves keep out the sky", G_LOOK,
        "Less sky light inside trees, under cars and roofs.",
        "Percent. 0: every light ray gets the whole sky."),
    m(Id::MenuLanguage, "Menu language", G_LOOK, "0: as Windows, 1: Turkish, 2: English.", "Row of the QUALITY page."),
    m(Id::LoadingScreen, "Loading screen", G_LOOK,
        "A gold bar with the progress in place of the black window at the start.",
        "Counts from the next start."),
    m(Id::WhiteBalance, "Auto white balance", G_LOOK, "1: the title's own. 0: off.", "Row of the QUALITY page."),
    m(Id::MemoryByRoom, "Remembered light by room", G_LOOK,
        "The street's light does not count in a room.",
        "Off: rooms are too bright after coming in."),
];

fn meta_of(id: Id) -> &'static Meta {
    META.iter().find(|m| m.id == id).unwrap_or(&META[0])
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Item {
    Header(u8),
    Switch(usize),
    /// A skip policy; 0: all of them.
    Skip(u8),
    Preset(usize),
    SavePreset,
    Reset,
}

const MAX_PRESETS: usize = 32;
const MAX_ITEMS: usize = live::COUNT + GROUP_NAMES.len() + 16 + MAX_PRESETS + 2;

/// Visible rows of the DEVELOPER page: group headers, the rows of open
/// groups, then reset.
fn items() -> ([Item; MAX_ITEMS], usize) {
    let collapsed = COLLAPSED.load(Relaxed);
    let mut out = [Item::Reset; MAX_ITEMS];
    let mut n = 0;
    let mut add = |item| {
        out[n] = item;
        n += 1;
    };
    for g in 0..GROUP_NAMES.len() as u8 {
        add(Item::Header(g));
        if collapsed & (1 << g) != 0 {
            continue;
        }
        match g {
            G_SKIP => {
                let (groups, count) = skip_groups();
                if count > 0 {
                    add(Item::Skip(0));
                }
                groups[..count].iter().for_each(|&p| add(Item::Skip(p)));
            }
            G_PRESETS => {
                let count = PRESETS.lock().unwrap_or_else(|e| e.into_inner()).len();
                (0..count.min(MAX_PRESETS)).for_each(|i| add(Item::Preset(i)));
                add(Item::SavePreset);
            }
            _ => META.iter().enumerate().filter(|(_, m)| m.group == g).for_each(|(i, _)| add(Item::Switch(i))),
        }
    }
    add(Item::Reset);
    (out, n)
}

fn group_counts(g: u8) -> (usize, usize) {
    match g {
        G_SKIP => {
            let (groups, n) = skip_groups();
            (n, groups[..n].iter().filter(|&&p| !skip::group_on(p)).count())
        }
        G_PRESETS => (PRESETS.lock().unwrap_or_else(|e| e.into_inner()).len(), 0),
        _ => {
            let of = META.iter().filter(|m| m.group == g);
            (of.clone().count(), of.filter(|m| !live::is_default(m.id)).count())
        }
    }
}

// ---- Keys ----

pub(crate) fn is_open() -> bool {
    OPEN.load(Relaxed)
}

pub(crate) fn page() -> Page {
    PAGES[usize::from(PAGE.load(Relaxed)) % PAGES.len()]
}

pub(crate) fn cursor() -> usize {
    CURSOR.load(Relaxed)
}

/// Called from the HUD hotkey poll (~30 Hz, render thread and keep-alive).
pub(super) fn poll_keys(foreground: bool) {
    if !foreground {
        KEY_DOWN.store(0, Relaxed);
        return;
    }
    let n = if is_open() { KEYS.len() } else { 2 };
    let mut down = 0u32;
    for (i, &vk) in KEYS[..n].iter().enumerate() {
        // SAFETY: a plain Win32 key state query with no pointers.
        if unsafe { GetAsyncKeyState(vk) } < 0 {
            down |= 1 << i;
        }
    }
    let prev = KEY_DOWN.swap(down, Relaxed);
    let mut pressed = down & !prev;
    if down != 0 {
        let now = uptime_ms();
        if pressed != 0 {
            REPEAT_AT.store(now + REPEAT_AFTER_MS, Relaxed);
        } else if down & K_REPEAT != 0 && now >= REPEAT_AT.load(Relaxed) {
            REPEAT_AT.store(now + REPEAT_EVERY_MS, Relaxed);
            pressed = down & K_REPEAT;
        }
    }
    if pressed != 0 {
        handle(pressed);
    }
}

/// Applies a mask of newly pressed keys (bits as in `KEYS`).
pub(crate) fn handle(pressed: u32) {
    if pressed & K_TOGGLE != 0 {
        let open = !OPEN.load(Relaxed);
        OPEN.store(open, Relaxed);
        victory_hle::modules::gameinput::MENU_OPEN.store(open, Relaxed);
        if open {
            refresh_presets();
        }
        println!("oldwolf live menu | open={} frame={}", u8::from(open), live::frame());
        return;
    }
    if !is_open() {
        return;
    }
    if pressed & K_TAB != 0 {
        PAGE.store((PAGE.load(Relaxed) + 1) % PAGES.len() as u8, Relaxed);
        CURSOR.store(0, Relaxed);
        return;
    }
    let page = page();
    let rows = row_count(page);
    if rows > 0 {
        let cur = cursor().min(rows - 1);
        if pressed & K_UP != 0 {
            CURSOR.store((cur + rows - 1) % rows, Relaxed);
        } else if pressed & K_DOWN != 0 {
            CURSOR.store((cur + 1) % rows, Relaxed);
        }
        let cur = cursor().min(rows - 1);
        if pressed & K_LEFT != 0 {
            act(page, cur, -1);
        } else if pressed & (K_RIGHT | K_ENTER) != 0 {
            act(page, cur, 1);
        }
        if pressed & K_AB != 0 {
            let id = match page {
                Page::Developer => match items().0[cur] {
                    Item::Switch(i) => Some(META[i].id),
                    _ => None,
                },
                _ => None,
            };
            match id {
                Some(id) => toggle_ab(id),
                None => stop_ab(),
            }
        }
    } else if pressed & K_AB != 0 {
        stop_ab();
    }
    if pressed & K_MARK != 0 {
        live::mark();
        toast(COL_LABEL, format_args!("Marked frame {}", live::frame()));
    }
}

fn stop_ab() {
    if live::ab_active().is_some() {
        live::ab_stop();
        toast(COL_GOLD, format_args!("A/B stopped"));
    }
}

fn row_count(page: Page) -> usize {
    match page {
        Page::Quality => QUALITY_ROWS,
        Page::Status => 0,
        Page::Developer => items().1,
    }
}

/// Policies present in the loaded skip list (1 = always, 2..=15 = 1 in N).
fn skip_groups() -> ([u8; 15], usize) {
    let counts = skip::group_counts();
    let mut out = [0u8; 15];
    let mut n = 0;
    for p in 1..16u8 {
        if counts[usize::from(p)] > 0 {
            out[n] = p;
            n += 1;
        }
    }
    (out, n)
}

fn skip_on(p: u8) -> bool {
    if p != 0 {
        return skip::group_on(p);
    }
    let (groups, n) = skip_groups();
    groups[..n].iter().all(|&p| skip::group_on(p))
}

fn skip_name(line: &mut Line, p: u8) {
    line.clear();
    let _ = match p {
        0 => line.write_str("All skip groups"),
        1 => line.write_str("Always skip"),
        _ => write!(line, "Run 1 in {p}"),
    };
}

/// Next value for one menu step. Bool flips; Int moves one step inside min..=max.
pub(crate) fn step_value(kind: Kind, cur: i64, dir: i64) -> i64 {
    match kind {
        Kind::Bool { .. } => 1 - cur.clamp(0, 1),
        Kind::Int { min, max, step, .. } => (cur + dir * step).clamp(min, max),
    }
}

fn on_off(on: bool) -> &'static str {
    if on { "ON" } else { "OFF" }
}

fn write_value(line: &mut Line, kind: Kind, v: i64) {
    match kind {
        Kind::Bool { .. } => {
            let _ = line.write_str(on_off(v != 0));
        }
        Kind::Int { .. } => {
            let _ = write!(line, "{v}");
        }
    }
}

fn act(page: Page, row: usize, dir: i64) {
    match page {
        Page::Quality => change_look(row, dir),
        Page::Status => {}
        Page::Developer => {
            let (items, n) = items();
            match items[row.min(n - 1)] {
                Item::Header(g) => {
                    COLLAPSED.fetch_xor(1 << g, Relaxed);
                }
                Item::Switch(i) => change_switch(&META[i], dir),
                Item::Skip(p) => {
                    let on = !skip_on(p);
                    skip::set_group(p, on);
                    let mut name = Line::new();
                    skip_name(&mut name, p);
                    toast(COL_GOLD, format_args!("{}: {}", name.as_str(), on_off(on)));
                }
                Item::Preset(i) => load_preset(i),
                Item::SavePreset => save_preset(),
                Item::Reset => {
                    let n = live::undo_menu();
                    toast(COL_GOLD, format_args!("{n} changes of this menu taken back"));
                }
            }
        }
    }
}

fn load_preset(i: usize) {
    let Some(name) = PRESETS.lock().unwrap_or_else(|e| e.into_inner()).get(i).cloned() else { return };
    let ok = live::load_preset(&name);
    println!("oldwolf live preset load | name={name} ok={}", u8::from(ok));
    if ok {
        toast(COL_GOLD, format_args!("Preset {name} loaded"));
    } else {
        toast(COL_RED, format_args!("Preset {name} failed to load"));
    }
}

fn save_preset() {
    let names = PRESETS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let name = (1..1000).map(|n| format!("p{n}")).find(|n| !names.contains(n)).unwrap_or_else(|| "p_last".into());
    match live::save_preset(&name) {
        Ok(()) => {
            println!("oldwolf live preset save | name={name} switches={}", live::non_default_text());
            toast(COL_GOLD, format_args!("Saved preset {name}"));
        }
        Err(error) => {
            println!("oldwolf live preset save failed | name={name} | {error}");
            toast(COL_RED, format_args!("Preset save failed"));
        }
    }
    refresh_presets();
}

fn change_switch(meta: &Meta, dir: i64) {
    let d = live::def(meta.id);
    let cur = live::int(meta.id);
    let next = step_value(d.kind, cur, dir);
    if next == cur && !d.startup_only {
        return;
    }
    let mut v = Line::new();
    write_value(&mut v, d.kind, next);
    // A restart-only switch is refused and logged by `request`.
    match live::request(meta.id, next, Source::Menu) {
        Ok(()) => {
            toast(COL_GOLD, format_args!("{}: {}", meta.label, v.as_str()));
            note_change(w(meta.label, meta.label), Some(v));
        }
        Err(_) => toast(COL_AMBER, format_args!("{}: needs a restart", meta.label)),
    }
}

fn refresh_presets() {
    let names = live::preset_names();
    *PRESETS.lock().unwrap_or_else(|e| e.into_inner()) = names;
}

fn toggle_ab(id: Id) {
    let running = live::ab_active();
    if running.is_some() {
        live::ab_stop();
    }
    let label = meta_of(id).label;
    if running == Some(id) {
        toast(COL_GOLD, format_args!("A/B stopped"));
    } else if live::ab_start(id, AB_PERIOD) {
        toast(COL_GOLD, format_args!("A/B started: {label}"));
    } else {
        println!("oldwolf live ab refused | name={} reason=restart", live::def(id).name);
        toast(COL_AMBER, format_args!("A/B refused: {label} needs a restart"));
    }
}

// ---- Toasts ----

struct Toast {
    line: Line,
    color: u32,
}

static TOAST: Mutex<Toast> = Mutex::new(Toast { line: Line::new(), color: 0 });
/// Uptime (ms) when the toast ends; 0 = none. Read every frame.
static TOAST_UNTIL: AtomicU64 = AtomicU64::new(0);

fn toast(color: u32, args: fmt::Arguments) {
    let mut t = TOAST.lock().unwrap_or_else(|e| e.into_inner());
    t.line.clear();
    let _ = t.line.write_fmt(args);
    t.color = color;
    println!("oldwolf live toast | {}", t.line.as_str());
    TOAST_UNTIL.store(uptime_ms() + TOAST_MS, Relaxed);
}

/// The line that says shaders or pipelines are being made (`SHADER_NOTICE`).
struct Notice {
    /// How many were done at the last look.
    done: AtomicU64,
    /// Uptime (ms) when it goes; 0: it is not there.
    until: AtomicU64,
}

/// How long it stays after the last one.
const NOTICE_MS: u64 = 1500;
static NOTICE: Notice = Notice { done: AtomicU64::new(0), until: AtomicU64::new(0) };

impl Notice {
    /// Whether it shows at `at`. One made between two looks counts as well.
    fn look(&self, [now, done]: [u64; 2], at: u64) -> bool {
        if now != 0 || self.done.load(Relaxed) != done {
            self.done.store(done, Relaxed);
            self.until.store(at + NOTICE_MS, Relaxed);
            return true;
        }
        let until = self.until.load(Relaxed);
        if until != 0 && at >= until {
            self.until.store(0, Relaxed);
        }
        at < until
    }

    fn draw(&self, q: &mut QuadWriter, width: u32, height: u32, row: u32, now: u64) -> [f32; 4] {
        let mut line = Line::new();
        let _ = match now {
            0 => line.write_str(w2("Shader hazır", "Shaders ready")),
            _ => write!(line, "{}: {now}", w2("Shader hazırlanıyor", "Preparing shaders")),
        };
        draw_line(q, width, height, row, if now == 0 { COL_GOLD } else { COL_AMBER }, line.as_str())
    }
}

/// True while the menu, a toast or the notice needs quads. A few atomic loads
/// when there is nothing.
pub(crate) fn wants_draw() -> bool {
    // The tests of this file run beside others that build pipelines.
    let notice = !cfg!(test) && live::on(Id::ShaderNotice) && NOTICE.look(crate::status::making(), uptime_ms());
    notice || is_open() || TOAST_UNTIL.load(Relaxed) != 0
}

/// What the HUD knows of the PC, for the STATUS page.
#[derive(Clone, Copy, Default)]
pub(super) struct Vitals {
    gpu_pct: f32,
    cpu_pct: f32,
    vram: u64,
    vram_budget: u64,
    ram: u64,
    ram_total: u64,
    draws: u64,
    compiling: u64,
}

impl Vitals {
    pub(super) fn of(snap: &HudSnapshot) -> Self {
        Self {
            gpu_pct: snap.gpu_busy_pct,
            cpu_pct: snap.cpu_total_pct,
            vram: snap.vram_used_bytes,
            vram_budget: snap.vram_budget_bytes,
            ram: snap.sys_ram_used_bytes,
            ram_total: snap.sys_ram_total_bytes,
            draws: snap.draws_per_frame,
            compiling: snap.pipelines_compiling,
        }
    }
}

/// The menu (if open) and the toast (if any). `None` = nothing drawn.
pub(super) fn draw_all(q: &mut QuadWriter, width: u32, height: u32, vitals: &Vitals) -> Option<[f32; 4]> {
    if width == 0 || height == 0 || !wants_draw() {
        return None;
    }
    let menu = is_open().then(|| draw(q, width, height, vitals));
    let toast = draw_toast(q, width, height);
    let notice = (NOTICE.until.load(Relaxed) != 0)
        .then(|| NOTICE.draw(q, width, height, u32::from(toast.is_some()), vitals.compiling));
    [menu, toast, notice].into_iter().flatten()
        .reduce(|b, t| [b[0].min(t[0]), b[1].min(t[1]), b[2].max(t[2]), b[3].max(t[3])])
}

fn draw_toast(q: &mut QuadWriter, width: u32, height: u32) -> Option<[f32; 4]> {
    let until = TOAST_UNTIL.load(Relaxed);
    if until == 0 {
        return None;
    }
    if uptime_ms() >= until {
        let _ = TOAST_UNTIL.compare_exchange(until, 0, Relaxed, Relaxed);
        return None;
    }
    let t = TOAST.lock().unwrap_or_else(|e| e.into_inner());
    Some(draw_line(q, width, height, 0, t.color, t.line.as_str()))
}

/// A line at the top in the middle; `row` 1 is under row 0.
fn draw_line(q: &mut QuadWriter, width: u32, height: u32, row: u32, color: u32, text: &str) -> [f32; 4] {
    let k = scale_for(height);
    let text = font::fit(Face::Body, text, 900.0);
    let w = (font::width(Face::Body, text) + 58.0) * k;
    let h = 44.0 * k;
    let x = ((width as f32 - w) * 0.5).floor();
    let y = ((20.0 + 54.0 * row as f32) * k).floor();
    let shadow = 4.0 * k;
    rrect(q, x + shadow, y + shadow, w, h, 8.0 * k, COL_SHADOW);
    rrect(q, x, y, w, h, 8.0 * k, COL_BG);
    rborder(q, x, y, w, h, 8.0 * k, 1.0, COL_GOLD_DIM);
    rrect(q, x + 18.0 * k, y + h * 0.5 - 5.0 * k, 10.0 * k, 10.0 * k, 5.0 * k, color);
    q.say(Face::Body, x + 38.0 * k, y + (h - font::line_height(Face::Body) * k) * 0.5, k, COL_TEXT, text);
    [x, y, x + w + shadow, y + h + shadow]
}

// ---- 1 s timing averages for the STATUS page ----

const GRAPH: usize = 120;
const CAUSES: usize = 24;
const TOP: usize = 6;
const TOP_SHOWN: usize = 5;
const W_WALL: usize = 0;
const W_RECORD: usize = 1;
const W_WAITS: usize = 2;
const W_GPU: usize = 3;

struct Stats {
    start_ms: u64,
    frames: u32,
    sum: [f64; 5],
    avg: [f32; 5],
    cause_name: [&'static str; CAUSES],
    cause_sum: [(u64, f64); CAUSES],
    causes: usize,
    top: [(&'static str, f32, f32); TOP],
    top_n: usize,
    /// record, waits, gpu, whole frame (ms), ring.
    graph: [[f32; 4]; GRAPH],
    head: usize,
    filled: usize,
}

impl Stats {
    const fn new() -> Self {
        Self {
            start_ms: 0,
            frames: 0,
            sum: [0.0; 5],
            avg: [0.0; 5],
            cause_name: [""; CAUSES],
            cause_sum: [(0, 0.0); CAUSES],
            causes: 0,
            top: [("", 0.0, 0.0); TOP],
            top_n: 0,
            graph: [[0.0; 4]; GRAPH],
            head: 0,
            filled: 0,
        }
    }

    fn roll(&mut self, now: u64) {
        let n = f64::from(self.frames.max(1));
        for i in 0..self.sum.len() {
            self.avg[i] = (self.sum[i] / n) as f32;
            self.sum[i] = 0.0;
        }
        let mut used = [false; CAUSES];
        self.top_n = 0;
        for t in 0..TOP {
            let mut best: Option<usize> = None;
            for i in 0..self.causes {
                if !used[i] && best.is_none_or(|b| self.cause_sum[i].1 > self.cause_sum[b].1) {
                    best = Some(i);
                }
            }
            let Some(b) = best else { break };
            used[b] = true;
            self.top[t] = (
                self.cause_name[b],
                (self.cause_sum[b].0 as f64 / n) as f32,
                (self.cause_sum[b].1 / n) as f32,
            );
            self.top_n = t + 1;
        }
        self.causes = 0;
        self.frames = 0;
        self.start_ms = now;
    }
}

static STATS: Mutex<Stats> = Mutex::new(Stats::new());

/// One world frame from `hud::record_frame` (raw, not smoothed). Also feeds
/// the A/B run, which takes per-side medians.
pub(crate) fn note_frame(wall_ms: f32, bd: &FrameBreakdownMs) {
    let waits = bd.submit_wait + bd.fence + bd.label_wait;
    live::ab_sample(live::Sample {
        wall: wall_ms,
        gpu: bd.render_gpu,
        record: bd.record,
        submit_wait: bd.submit_wait,
    });
    let mut s = STATS.lock().unwrap_or_else(|e| e.into_inner());
    let head = s.head;
    s.graph[head] = [bd.record, waits, bd.render_gpu, wall_ms];
    s.head = (head + 1) % GRAPH;
    s.filled = (s.filled + 1).min(GRAPH);
    let values = [wall_ms, bd.record, waits, bd.render_gpu, bd.submit_wait];
    for (acc, v) in s.sum.iter_mut().zip(values) {
        *acc += f64::from(v);
    }
    s.frames += 1;
    let now = uptime_ms();
    if s.start_ms == 0 {
        s.start_ms = now;
    } else if now.saturating_sub(s.start_ms) >= 1000 {
        s.roll(now);
    }
}

/// Wait-diag causes of one frame (only while WAIT_DIAG is on).
pub(crate) fn note_causes(causes: impl Iterator<Item = (&'static str, u64, Duration)>) {
    let mut s = STATS.lock().unwrap_or_else(|e| e.into_inner());
    for (name, count, elapsed) in causes {
        let ms = elapsed.as_secs_f64() * 1000.0;
        let i = match (0..s.causes).find(|&i| s.cause_name[i] == name) {
            Some(i) => i,
            None if s.causes < CAUSES => {
                let i = s.causes;
                s.causes += 1;
                s.cause_name[i] = name;
                s.cause_sum[i] = (0, 0.0);
                i
            }
            None => continue,
        };
        s.cause_sum[i].0 += count;
        s.cause_sum[i].1 += ms;
    }
}

// ---- Drawing helpers ----

/// A fixed stack line for menu text.
#[derive(Clone, Copy)]
struct Line {
    buf: [u8; 192],
    len: usize,
}

impl Line {
    const fn new() -> Self {
        Self { buf: [0; 192], len: 0 }
    }

    fn clear(&mut self) -> &mut Self {
        self.len = 0;
        self
    }

    fn as_str(&self) -> &str {
        std::str::from_utf8(&self.buf[..self.len]).unwrap_or("")
    }
}

impl fmt::Write for Line {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let mut n = s.len().min(self.buf.len() - self.len);
        while !s.is_char_boundary(n) {
            n -= 1;
        }
        self.buf[self.len..self.len + n].copy_from_slice(&s.as_bytes()[..n]);
        self.len += n;
        Ok(())
    }
}

/// The menu is laid out for 1080 lines; other outputs scale it.
pub(crate) fn scale_for(height: u32) -> f32 {
    height as f32 / 1080.0
}

/// Row height of the QUALITY and the DEVELOPER page.
const ROW: f32 = 42.0;
const ROW_SMALL: f32 = 30.0;
const WIDTH: f32 = 640.0;
const MARGIN: f32 = 24.0;
const PAD: f32 = 22.0;

/// Where text of `face` starts in a row of height `h` at `y`.
fn middle(face: Face, y: f32, h: f32, k: f32) -> f32 {
    y + (h - font::line_height(face)) * 0.5 * k
}

/// Text that ends at `right`. Returns where it starts.
fn say_right(q: &mut QuadWriter, face: Face, right: f32, y: f32, k: f32, color: u32, s: &str) -> f32 {
    let x = right - font::width(face, s) * k;
    q.say(face, x, y, k, color, s);
    x
}

/// A filled rectangle with rounded corners (3 strips per corner, no overlap).
fn rrect(q: &mut QuadWriter, x: f32, y: f32, w: f32, h: f32, r: f32, color: u32) {
    let r = r.min(w * 0.5).min(h * 0.5).floor();
    if r < 2.0 {
        q.rect(x, y, w, h, color);
        return;
    }
    q.rect(x, y + r, w, h - 2.0 * r, color);
    const STRIPS: usize = 3;
    let sh = r / STRIPS as f32;
    for i in 0..STRIPS {
        let d = r - (i as f32 + 0.5) * sh;
        let inset = (r - (r * r - d * d).max(0.0).sqrt()).round();
        q.rect(x + inset, y + i as f32 * sh, w - 2.0 * inset, sh, color);
        q.rect(x + inset, y + h - (i as f32 + 1.0) * sh, w - 2.0 * inset, sh, color);
    }
}

/// A `t` px outline with rounded corners.
fn rborder(q: &mut QuadWriter, x: f32, y: f32, w: f32, h: f32, r: f32, t: f32, color: u32) {
    let r = r.min(w * 0.5).min(h * 0.5).floor();
    if r < 2.0 {
        q.border(x, y, w, h, t, color);
        return;
    }
    q.rect(x + r, y, w - 2.0 * r, t, color);
    q.rect(x + r, y + h - t, w - 2.0 * r, t, color);
    q.rect(x, y + r, t, h - 2.0 * r, color);
    q.rect(x + w - t, y + r, t, h - 2.0 * r, color);
    let n = ((r * 1.2 / t).ceil() as usize).max(2);
    for i in 0..n {
        let a = (i as f32 + 0.5) / n as f32 * std::f32::consts::FRAC_PI_2;
        let sx = (r - r * a.cos()).round();
        let sy = (r - r * a.sin()).round();
        q.rect(x + sx, y + sy, t, t, color);
        q.rect(x + w - sx - t, y + sy, t, t, color);
        q.rect(x + sx, y + h - sy - t, t, t, color);
        q.rect(x + w - sx - t, y + h - sy - t, t, t, color);
    }
}

/// A scrolling list of rows `row_h` high. Draws the selection, calls `row`
/// for each visible row and says how many are hidden. Returns the end y.
#[allow(clippy::too_many_arguments)]
fn draw_list<F: FnMut(&mut QuadWriter, usize, f32)>(
    q: &mut QuadWriter,
    k: f32,
    x: f32,
    w: f32,
    y: f32,
    bottom: f32,
    row_h: f32,
    n: usize,
    cur: usize,
    mut row: F,
) -> f32 {
    let step = row_h * k;
    let room = ((bottom - y) / step).floor().max(1.0) as usize;
    let visible = if n > room { room.saturating_sub(1).max(1) } else { n };
    let first = if n <= visible { 0 } else { cur.saturating_sub(visible / 2).min(n - visible) };
    let last = (first + visible).min(n);
    let mut yy = y;
    for i in first..last {
        if i == cur {
            rrect(q, x - 10.0 * k, yy, w + 20.0 * k, step - 2.0 * k, 6.0 * k, COL_SEL);
            q.rect(x - 10.0 * k, yy + 6.0 * k, 3.0 * k, step - 14.0 * k, COL_GOLD);
        }
        row(q, i, yy);
        yy += step;
    }
    if last - first < n {
        let mut line = Line::new();
        let _ = write!(line, "↑ {}   ↓ {}", first, n - last);
        say_right(q, Face::Small, x + w, middle(Face::Small, yy, row_h, k), k, COL_MUTED, line.as_str());
        yy += step;
    }
    yy
}

/// A box with a title line and one sentence in up to two lines.
const NOTE_H: f32 = 86.0;

fn note(q: &mut QuadWriter, k: f32, x: f32, y: f32, w: f32, title: (&str, u32), right: &str, text: &str) {
    rrect(q, x - 10.0 * k, y, w + 20.0 * k, NOTE_H * k, 8.0 * k, COL_BG_WELL);
    let ty = y + 8.0 * k;
    let ex = q.say(Face::Bold, x, ty, k, title.1, font::fit(Face::Bold, title.0, w / k));
    let rw = font::width(Face::Small, right) * k;
    if !right.is_empty() && ex + 12.0 * k + rw <= x + w {
        q.say(Face::Small, x + w - rw, ty + 4.0 * k, k, COL_MUTED, right);
    }
    let lh = font::line_height(Face::Small) * k;
    let (a, b) = font::wrap(Face::Small, text, w / k);
    let ty = ty + 28.0 * k;
    q.say(Face::Small, x, ty, k, COL_TEXT, a);
    q.say(Face::Small, x, ty + lh, k, COL_TEXT, b);
}

// ---- The panel ----

type AbView = (Id, [i64; 2], usize, live::AbStats, live::AbStats);

/// Draws the open menu on the right, never over the screen's centre.
/// Returns its bounds `(x0, y0, x1, y1)`.
pub(super) fn draw(q: &mut QuadWriter, width: u32, height: u32, vitals: &Vitals) -> [f32; 4] {
    let k = scale_for(height);
    let (wp, hp) = (width as f32, height as f32);
    let margin = (MARGIN * k).floor();
    let pw = (WIDTH * k).min(wp * 0.5 - 2.0 * margin).floor();
    let x0 = (wp - margin - pw).floor();
    let y0 = margin;
    let x = x0 + PAD * k;
    let w = pw - 2.0 * PAD * k;
    let page = page();
    let start = q.out.len();
    let mut line = Line::new();
    let avg = STATS.lock().unwrap_or_else(|e| e.into_inner()).avg;
    let wall = avg[W_WALL];
    let fps = if wall > 0.0 { 1000.0 / wall } else { 0.0 };

    // The name on the left, fps and frame time on the right.
    let mut y = y0 + 16.0 * k;
    q.wolf_logo(x, y, (48.0 * k).floor());
    q.say(Face::Title, x + 60.0 * k, y + 3.0 * k, k, COL_GOLD, "Gold Wolf");
    let _ = write!(line.clear(), "{fps:.1} fps");
    say_right(q, Face::Title, x + w, y - 4.0 * k, k, fps_color(fps), line.as_str());
    let _ = write!(line.clear(), "{wall:.1} ms");
    if let Some(shown) = frame_gen::shown_fps() {
        let _ = write!(line, " · {} {shown:.0}", w2("ekranda", "shown"));
    }
    say_right(q, Face::Small, x + w, y + 32.0 * k, k, COL_MUTED, line.as_str());
    y += 62.0 * k;

    // The pages.
    let tab_w = w / PAGES.len() as f32;
    for (i, name) in PAGE_NAMES.iter().enumerate() {
        let on = PAGES[i] == page;
        let tx = x + i as f32 * tab_w;
        let tw = font::width(Face::Bold, name.get()) * k;
        let color = if on { COL_GOLD } else { COL_MUTED };
        q.say(Face::Bold, tx + (tab_w - tw) * 0.5, y, k, color, name.get());
        let (h, color) = if on { (3.0 * k, COL_GOLD) } else { (1.0, COL_GOLD_LINE) };
        q.rect(tx, y + 38.0 * k - h, tab_w, h, color);
    }
    y += 50.0 * k;

    let footer_h = 34.0 * k;
    let bottom = hp - margin - 14.0 * k - footer_h;
    let list_bottom = bottom - (NOTE_H + 12.0) * k;
    let cur = cursor();
    y = match page {
        Page::Quality => draw_quality(q, k, x, w, y, list_bottom, cur, wall),
        Page::Status => draw_status(q, k, x, w, y, wall, &avg, vitals),
        Page::Developer => draw_developer(q, k, x, w, y, list_bottom, cur),
    };

    // What the keys do.
    y += 10.0 * k;
    q.rect(x, y, w, 1.0, COL_GOLD_LINE);
    y += 8.0 * k;
    let keys: &[(&str, Words)] = match page {
        Page::Quality => &[("↑↓", self::w("Seç", "Select")), ("←→", self::w("Değiştir", "Change")), ("Tab", self::w("Sayfa", "Page")), ("F1", self::w("Kapat", "Close"))],
        Page::Status => &[("Tab", self::w("Sayfa", "Page")), ("F1", self::w("Kapat", "Close"))],
        Page::Developer => &[("↑↓", self::w("Seç", "Select")), ("←→", self::w("Değiştir", "Change")), ("F2", self::w("A/B", "A/B")), ("F5", self::w("İşaret", "Mark")), ("Tab", self::w("Sayfa", "Page")), ("F1", self::w("Kapat", "Close"))],
    };
    let mut kx = x;
    for (key, what) in keys {
        let cap = (font::width(Face::Small, key) + 14.0) * k;
        rrect(q, kx, y, cap, 25.0 * k, 5.0 * k, COL_BG_WELL);
        rborder(q, kx, y, cap, 25.0 * k, 5.0 * k, 1.0, COL_GOLD_DIM);
        q.say(Face::Small, kx + 7.0 * k, y, k, COL_GOLD, key);
        kx = q.say(Face::Small, kx + cap + 7.0 * k, y, k, COL_MUTED, what.get()) + 16.0 * k;
    }
    y += 26.0 * k + 14.0 * k;

    // The panel goes behind everything drawn so far.
    let h = (y - y0).min(hp - 2.0 * margin);
    let shadow = 4.0 * k;
    let content_end = q.out.len();
    rrect(q, x0 + shadow, y0 + shadow, pw, h, 12.0 * k, COL_SHADOW);
    rrect(q, x0, y0, pw, h, 12.0 * k, COL_BG);
    rborder(q, x0, y0, pw, h, 12.0 * k, 1.0, COL_GOLD_DIM);
    let bg = q.out.len() - content_end;
    q.out[start..].rotate_right(bg);
    [x0, y0, x0 + pw + shadow, y0 + h + shadow]
}

/// `<` value `>` with one bar per step, right-aligned at `right`.
#[allow(clippy::too_many_arguments)]
fn stepper(q: &mut QuadWriter, k: f32, right: f32, y: f32, at: usize, steps: usize, own: usize, text: &str, color: u32) {
    const BARS: f32 = 112.0;
    const VALUE: f32 = 84.0;
    let ty = middle(Face::Bold, y, ROW, k);
    let arrow = |on: bool| if on { COL_GOLD } else { COL_STEP_OFF };
    say_right(q, Face::Bold, right, ty, k, arrow(at + 1 < steps), "›");
    let vx = right - (14.0 + VALUE) * k;
    let tw = font::width(Face::Bold, text) * k;
    q.say(Face::Bold, vx + (VALUE * k - tw) * 0.5, ty, k, color, text);
    q.say(Face::Bold, vx - 12.0 * k, ty, k, arrow(at > 0), "‹");
    let bx = vx - (26.0 + BARS) * k;
    let gap = 3.0 * k;
    let bw = (BARS * k - gap * (steps as f32 - 1.0)) / steps as f32;
    for i in 0..steps {
        let on = i <= at;
        let sx = bx + i as f32 * (bw + gap);
        q.rect(sx, y + 17.0 * k, bw, 6.0 * k, if on { color } else { COL_STEP_OFF });
        if i == own {
            // The console's own step.
            q.rect(sx, y + 26.0 * k, bw, 2.0 * k, COL_MUTED);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_quality(q: &mut QuadWriter, k: f32, x: f32, w: f32, y: f32, bottom: f32, cur: usize, wall: f32) -> f32 {
    let mut line = Line::new();
    let now = preset();
    let end = draw_list(q, k, x, w, y, bottom - 40.0 * k, ROW, QUALITY_ROWS, cur, |q, i, yy| {
        let ty = middle(Face::Body, yy, ROW, k);
        if i == 0 {
            q.say(Face::Bold, x, ty, k, COL_GOLD, w2("Hazır ayar", "Preset"));
            // The three presets side by side; none lit: the rows are mixed.
            let mut right = x + w;
            for p in (0..PRESET_NAMES.len()).rev() {
                let name = PRESET_NAMES[p].get();
                let pw = (font::width(Face::Bold, name) + 26.0) * k;
                let on = now == Some(p);
                let (fill, ink) = if on { (COL_GOLD, rgba(12, 14, 20, 255)) } else { (COL_STEP_OFF, COL_TEXT) };
                rrect(q, right - pw, yy + 6.0 * k, pw, 28.0 * k, 7.0 * k, fill);
                q.say(Face::Bold, right - pw + 13.0 * k, middle(Face::Bold, yy, ROW - 2.0, k), k, ink, name);
                right -= pw + 8.0 * k;
            }
            if now.is_none() {
                say_right(q, Face::Small, right - 4.0 * k, middle(Face::Small, yy, ROW, k), k, COL_GOLD, CUSTOM.get());
            }
        } else if let Some(look) = LOOKS.get(i - 1) {
            let v = live::int(look.id);
            let own = live::default_value(look.id);
            let color = match () {
                () if !look.works() => COL_STEP_OFF,
                () if v == own => COL_TEXT,
                () => COL_GOLD,
            };
            q.say(Face::Body, x, ty, k, if look.works() { COL_TEXT } else { COL_MUTED }, look.name.get());
            look_value(&mut line, look, v);
            stepper(q, k, x + w, yy, nearest(look.steps, v), look.steps.len(), nearest(look.steps, own), line.as_str(), color);
        } else {
            q.say(Face::Body, x, ty, k, COL_TEXT, "Dil · Language");
            say_right(q, Face::Bold, x + w, middle(Face::Bold, yy, ROW, k), k, COL_TEXT, w2("‹ Türkçe ›", "‹ English ›"));
        }
    });

    // What the last change did to the frame time.
    let mut y = end + 6.0 * k;
    if let Some(c) = CHANGE.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        if c.after == 0.0 && uptime_ms() >= c.at_ms + SETTLE_MS {
            c.after = wall;
        }
        line.clear();
        let _ = line.write_str(c.name.get());
        if let Some(v) = &c.value {
            let _ = write!(line, " {}", v.as_str());
        }
        let name = font::fit(Face::Small, line.as_str(), w / k * 0.55);
        q.say(Face::Small, x, y, k, COL_MUTED, name);
        let mut result = Line::new();
        let color = if c.after == 0.0 {
            let _ = result.write_str(w2("ölçülüyor...", "measuring..."));
            COL_MUTED
        } else {
            let _ = write!(result, "{:.1} → {:.1} ms", c.before, c.after);
            // A second's average of a moving scene is no finer than this.
            match c.after - c.before {
                d if d < -1.5 => COL_GREEN,
                d if d > 1.5 => COL_AMBER,
                _ => COL_TEXT,
            }
        };
        say_right(q, Face::Bold, x + w, y - 3.0 * k, k, color, result.as_str());
    } else {
        q.say(Face::Small, x, y, k, COL_MUTED, w2("Bir ayarı değiştir, kaç ms kazandırdığı burada yazar.", "Change a row to see here how many ms it gives."));
    }
    y += 34.0 * k;

    let (title, text) = match cur {
        0 => (w2("Hazır ayar", "Preset"), w2(
            "Konsol: oyunun kendi görüntüsü. Potato: her şey en düşükte, ne kadar hızlanabildiğini görmek için.",
            "Console: the title's own picture. Potato: everything at its lowest, to see how fast it can get.")),
        i => match LOOKS.get(i - 1) {
            Some(look) if !look.works() => (look.name.get(), OFF_THIS_RUN.get()),
            Some(look) if look.id == Id::FrameGen => (look.name.get(), frame_gen_note().unwrap_or(look.what).get()),
            Some(look) if look.id == Id::RenderScale && title_look::rescale_now() => (
                look.name.get(),
                w2("Düşük = hızlı ama bulanık. Değişince ekran bir an kararır, hemen uygulanır.",
                   "Lower = faster, less sharp. Screen blanks briefly and applies live."),
            ),
            Some(look) if look.id == Id::Upscaler && title_look::rescale_now() => (
                look.name.get(),
                w2("Resmi ekrana büyüten yöntem. Değişince ekran bir an kararır, hemen uygulanır.",
                   "What scales the picture up. Screen blanks briefly and applies live."),
            ),
            Some(look) => (look.name.get(), look.what.get()),
            None => ("Dil · Language", "Türkçe / English"),
        },
    };
    note(q, k, x, y, w, (title, COL_GOLD), "", text);
    y + NOTE_H * k
}

fn w2(tr: &'static str, en: &'static str) -> &'static str {
    w(tr, en).get()
}

/// Which side holds the frame back: the card when it is never without work.
fn limit(gpu_pct: f32) -> (Words, Words, u32) {
    if gpu_pct >= 95.0 {
        (w("Sınır: ekran kartı", "Limit: graphics card"),
            w("Kart hiç boş kalmıyor. Çizim uzaklığını azaltmak hızlandırır.", "The card never waits. Drawing less far makes it faster."), BD_GPU)
    } else if gpu_pct >= 80.0 {
        (w("Sınır: ikisi birden", "Limit: both"),
            w("Kart ara sıra işlemciyi bekliyor.", "The card waits for the processor now and then."), COL_AMBER)
    } else {
        (w("Sınır: işlemci", "Limit: processor"),
            w("Kart boş kalıp işlemciyi bekliyor. Kalabalık, trafik ve nesne sayısı en çok burada etkili.",
                "The card waits for the processor. Crowd, traffic and object distance matter most."), COL_RED)
    }
}

/// Memory: full is trouble. A busy card or processor is not.
fn fullness(part: f32) -> u32 {
    if part > 0.95 { COL_RED } else if part > 0.85 { COL_AMBER } else { COL_GREEN }
}

/// A name, a bar and a value.
#[allow(clippy::too_many_arguments)]
fn meter(q: &mut QuadWriter, k: f32, x: f32, y: f32, w: f32, name: &str, part: f32, value: &str, color: u32) {
    let ty = middle(Face::Body, y, 34.0, k);
    q.say(Face::Body, x, ty, k, COL_TEXT, name);
    say_right(q, Face::Bold, x + w, ty, k, COL_TEXT, value);
    let bx = x + 170.0 * k;
    let bw = (w - 330.0 * k).max(0.0);
    rrect(q, bx, y + 13.0 * k, bw, 9.0 * k, 3.0 * k, COL_STEP_OFF);
    q.rect(bx, y + 13.0 * k, bw * part.clamp(0.0, 1.0), 9.0 * k, color);
}

#[allow(clippy::too_many_arguments)]
fn draw_status(q: &mut QuadWriter, k: f32, x: f32, w: f32, mut y: f32, wall: f32, avg: &[f32; 5], v: &Vitals) -> f32 {
    let mut line = Line::new();
    let (title, text, color) = limit(v.gpu_pct);
    note(q, k, x, y, w, (title.get(), color), "", text.get());
    y += (NOTE_H + 14.0) * k;

    let gib = |b: u64| b as f32 / (1u64 << 30) as f32;
    let part = |a: u64, b: u64| if b > 0 { a as f32 / b as f32 } else { 0.0 };
    percent(&mut line, v.gpu_pct);
    meter(q, k, x, y, w, w2("Ekran kartı", "Graphics card"), v.gpu_pct / 100.0, line.as_str(), BD_GPU);
    y += 34.0 * k;
    percent(&mut line, v.cpu_pct);
    meter(q, k, x, y, w, w2("İşlemci", "Processor"), v.cpu_pct / 100.0, line.as_str(), BD_GPU);
    y += 34.0 * k;
    let _ = write!(line.clear(), "{:.1} / {:.1} GB", gib(v.vram), gib(v.vram_budget));
    meter(q, k, x, y, w, w2("Kart belleği", "Card memory"), part(v.vram, v.vram_budget), line.as_str(), fullness(part(v.vram, v.vram_budget)));
    y += 34.0 * k;
    let _ = write!(line.clear(), "{:.1} / {:.1} GB", gib(v.ram), gib(v.ram_total));
    meter(q, k, x, y, w, w2("RAM", "Memory"), part(v.ram, v.ram_total), line.as_str(), fullness(part(v.ram, v.ram_total)));
    y += 44.0 * k;

    // The last 120 frames against 33.3 ms.
    let (graph, head, filled, top, top_n) = {
        let st = STATS.lock().unwrap_or_else(|e| e.into_inner());
        (st.graph, st.head, st.filled, st.top, st.top_n)
    };
    let peak = graph.iter().fold(50.0f32, |m, v| m.max(v[3]));
    q.say(Face::Small, x, y, k, COL_MUTED, w2("Son 120 kare · yeşil çizgi 30 fps", "Last 120 frames · green line 30 fps"));
    let _ = write!(line.clear(), "{} {peak:.0} ms", w2("en yavaş", "slowest"));
    say_right(q, Face::Small, x + w, y, k, COL_MUTED, line.as_str());
    y += 28.0 * k;
    let gh = 120.0 * k;
    rrect(q, x, y, w, gh, 4.0 * k, COL_BG_WELL);
    let bw = w / GRAPH as f32;
    for i in GRAPH - filled..GRAPH {
        let ms = graph[(head + i) % GRAPH][3];
        let h = (ms / peak * gh).min(gh);
        let color = fps_color(if ms > 0.0 { 1000.0 / ms } else { 0.0 });
        q.rect(x + i as f32 * bw, y + gh - h, (bw - k).max(1.0), h, color);
    }
    q.rect(x, (y + gh - 33.33 / peak * gh).floor(), w, (2.0 * k).max(1.0), COL_GREEN);
    y += gh + 14.0 * k;

    let half = w * 0.5;
    let mut fact = |q: &mut QuadWriter, col: f32, y: f32, name: &str, args: fmt::Arguments| {
        let _ = line.clear().write_fmt(args);
        q.say(Face::Small, x + col * half, y, k, COL_MUTED, name);
        say_right(q, Face::Small, x + (col + 1.0) * half - 14.0 * k * (1.0 - col), y, k, COL_TEXT, line.as_str());
    };
    fact(q, 0.0, y, w2("Kare", "Frame"), format_args!("{wall:.1} ms"));
    fact(q, 1.0, y, w2("Kartın işi", "Card's work"), format_args!("{:.1} ms", avg[W_GPU]));
    y += 26.0 * k;
    fact(q, 0.0, y, w2("Çizim sayısı", "Draws"), format_args!("{}", v.draws));
    fact(q, 1.0, y, w2("Hazırlanan shader", "Shaders in work"), format_args!("{}", v.compiling));
    if let Some((held, room)) = victory_hle::modules::kept::holds() {
        y += 26.0 * k;
        fact(q, 0.0, y, w2("Yükleme önbelleği", "Loads kept"), format_args!("{:.1} GB", gib(held)));
        fact(q, 1.0, y, w2("Kendi seçtiği sınır", "Limit it chose"), format_args!("{:.1} GB", gib(room)));
    }
    y += 30.0 * k;

    // Wait causes (only while WAIT_DIAG is on).
    for &(name, _, ms) in top.iter().take(top_n.min(TOP_SHOWN)) {
        fact(q, 0.0, y, name, format_args!("{ms:.0} ms"));
        y += 24.0 * k;
    }
    if let Some(ab) = live::ab_stats() {
        y = draw_ab(q, k, x, w, y, &ab);
    }
    y
}

fn draw_ab(q: &mut QuadWriter, k: f32, x: f32, w: f32, y: f32, ab: &AbView) -> f32 {
    let (id, values, side, a, b) = ab;
    let d = live::def(*id);
    let mut line = Line::new();
    let mut side_text = [Line::new(); 2];
    for (text, &v) in side_text.iter_mut().zip(values) {
        write_value(text, d.kind, v);
    }
    let [va, vb] = &side_text;
    let _ = write!(line, "{} {:.1} ms · {} {:.1} ms   ({} / {})", va.as_str(), a.wall, vb.as_str(), b.wall, a.samples, b.samples);
    let mut now = Line::new();
    let _ = write!(now, "{} {}", w2("şimdi", "now"), side_text[(*side).min(1)].as_str());
    let color = if b.wall < a.wall { COL_GREEN } else { COL_AMBER };
    note(q, k, x, y, w, (meta_of(*id).label, color), now.as_str(), line.as_str());
    y + (NOTE_H + 6.0) * k
}

fn draw_developer(q: &mut QuadWriter, k: f32, x: f32, w: f32, mut y: f32, bottom: f32, cur: usize) -> f32 {
    let mut line = Line::new();
    let ab = live::ab_stats();
    if let Some(ab) = &ab {
        y = draw_ab(q, k, x, w, y, ab);
    }
    let (items, n) = items();
    let cur = cur.min(n - 1);
    let ab_id = ab.as_ref().map(|a| a.0);
    let end = draw_list(q, k, x, w, y, bottom, ROW_SMALL, n, cur, |q, i, yy| {
        draw_item(q, k, x, w, yy, items[i], ab_id, &mut line);
    });
    let y = end + 8.0 * k;
    let mut aux = Line::new();
    match items[cur] {
        Item::Switch(i) => {
            let meta = &META[i];
            let d = live::def(meta.id);
            let _ = write!(line.clear(), "{} {}", meta.what, meta.risk);
            let _ = write!(aux, "OLDWOLF_{} · default ", d.name);
            write_value(&mut aux, d.kind, live::default_value(meta.id));
            let _ = write!(aux, " · {}", live::source(meta.id).label());
            let mut name = Line::new();
            let _ = name.write_str(meta.label);
            // The long switch name does not fit beside the label: it leads the text.
            let mut text = Line::new();
            let _ = write!(text, "{}  {}", aux.as_str(), line.as_str());
            note(q, k, x, y, w, (name.as_str(), COL_LABEL), "", text.as_str());
        }
        Item::Header(g) => note(q, k, x, y, w, (GROUP_NAMES[usize::from(g)], COL_GOLD), "",
            w2("← veya → grubu açar, kapatır. Altın renk: varsayılandan farklı.", "← or → opens and closes the group. Gold: not the default.")),
        Item::Skip(_) => note(q, k, x, y, w, ("SKIP GROUPS", COL_GOLD), "", "OFF runs the shaders of that group again. Applies at once."),
        Item::Preset(_) | Item::SavePreset => note(q, k, x, y, w, ("PRESETS", COL_GOLD), "", "Enter loads or saves all switches. File: oldwolf-presets.txt"),
        Item::Reset => note(q, k, x, y, w, ("UNDO", COL_LABEL), "", "Takes back what was changed in this menu since the start, the QUALITY page too."),
    }
    y + NOTE_H * k
}

#[allow(clippy::too_many_arguments)]
fn draw_item(q: &mut QuadWriter, k: f32, x: f32, w: f32, y: f32, item: Item, ab_id: Option<Id>, line: &mut Line) {
    let right = x + w;
    let ty = middle(Face::Small, y, ROW_SMALL, k);
    let indent = x + 18.0 * k;
    let on_text = |q: &mut QuadWriter, on: bool| {
        let color = if on { COL_GREEN } else { COL_MUTED };
        say_right(q, Face::Small, right, ty, k, color, on_off(on));
    };
    match item {
        Item::Header(g) => {
            q.rect(x - 10.0 * k, y, w + 20.0 * k, ROW_SMALL * k - 2.0 * k, COL_ROW);
            let open = COLLAPSED.load(Relaxed) & (1 << g) == 0;
            q.say(Face::Small, x, ty, k, COL_GOLD_DIM, if open { "-" } else { "+" });
            q.say(Face::Small, indent, ty, k, COL_GOLD_DIM, GROUP_NAMES[usize::from(g)]);
            let (total, changed) = group_counts(g);
            line.clear();
            if changed > 0 {
                let _ = write!(line, "{changed} changed · ");
            }
            let _ = write!(line, "{total}");
            say_right(q, Face::Small, right, ty, k, if changed > 0 { COL_GOLD } else { COL_MUTED }, line.as_str());
        }
        Item::Switch(i) => {
            let meta = &META[i];
            let d = live::def(meta.id);
            let v = live::int(meta.id);
            let color = match () {
                () if d.startup_only => COL_MUTED,
                () if v != live::default_value(meta.id) => COL_GOLD,
                () => COL_TEXT,
            };
            let ex = q.say(Face::Small, indent, ty, k, color, meta.label);
            if ab_id == Some(meta.id) {
                q.say(Face::Small, ex + 12.0 * k, ty, k, COL_GREEN, "A/B");
            } else if d.startup_only {
                q.say(Face::Small, ex + 12.0 * k, ty, k, COL_MUTED, "(restart)");
            }
            match d.kind {
                Kind::Bool { .. } => on_text(q, v != 0),
                Kind::Int { .. } => {
                    let _ = write!(line.clear(), "‹ {v} ›");
                    say_right(q, Face::Small, right, ty, k, color, line.as_str());
                }
            }
        }
        Item::Skip(p) => {
            skip_name(line, p);
            q.say(Face::Small, indent, ty, k, COL_TEXT, line.as_str());
            on_text(q, skip_on(p));
        }
        Item::Preset(i) => {
            if let Some(name) = PRESETS.lock().unwrap_or_else(|e| e.into_inner()).get(i) {
                let _ = write!(line.clear(), "Load {name}");
                q.say(Face::Small, indent, ty, k, COL_TEXT, font::fit(Face::Small, line.as_str(), 480.0));
            }
        }
        Item::SavePreset => {
            q.say(Face::Small, indent, ty, k, COL_LABEL, "+ Save the present switches");
        }
        Item::Reset => {
            q.say(Face::Small, x, ty, k, COL_LABEL, "Undo all changes of this menu");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hud::HudQuad;
    use std::sync::MutexGuard;
    use std::time::Instant;

    /// The menu state is global; tests take turns.
    static LOCK: Mutex<()> = Mutex::new(());

    fn guard() -> MutexGuard<'static, ()> {
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn close() {
        if is_open() {
            handle(K_TOGGLE);
        }
        PAGE.store(0, Relaxed);
        CURSOR.store(0, Relaxed);
        COLLAPSED.store(COLLAPSED_DEFAULT, Relaxed);
        TOAST_UNTIL.store(0, Relaxed);
        live::set_for_test(Id::MenuLanguage, 1);
        *CHANGE.lock().unwrap() = None;
    }

    /// Opens DEVELOPER with every group open and the cursor on `id`.
    fn select(id: Id) {
        COLLAPSED.store(0, Relaxed);
        PAGE.store(2, Relaxed);
        let (items, n) = items();
        let i = (0..n)
            .find(|&i| matches!(items[i], Item::Switch(k) if META[k].id == id))
            .unwrap();
        CURSOR.store(i, Relaxed);
    }

    fn quads() -> Vec<HudQuad> {
        Vec::with_capacity(super::super::MAX_QUADS)
    }

    const SOME: Vitals = Vitals {
        gpu_pct: 97.0,
        cpu_pct: 88.0,
        vram: 6 << 30,
        vram_budget: 7 << 30,
        ram: 22 << 30,
        ram_total: 32 << 30,
        draws: 5174,
        compiling: 0,
    };

    #[test]
    fn live_menu_meta_covers_every_switch_once() {
        let _g = guard();
        for d in DEFS.iter() {
            assert_eq!(META.iter().filter(|m| m.id == d.id).count(), 1, "{}", d.name);
        }
        for meta in META.iter() {
            assert!(usize::from(meta.group) < GROUP_NAMES.len());
            assert!(meta.label.len() <= 30, "{} is too long", meta.label);
            assert!(!meta.what.is_empty() && !meta.risk.is_empty());
        }
        close();
        assert_eq!(items().1, GROUP_NAMES.len() + 1, "every group starts closed");
        COLLAPSED.store(0, Relaxed);
        assert!(items().1 > live::COUNT + GROUP_NAMES.len());
        close();
    }

    #[test]
    fn live_menu_rows_hold_every_preset() {
        for look in &LOOKS {
            for p in 0..3 {
                let v = look.of_preset(p);
                assert!(look.steps.contains(&v), "{} has no step {v}", look.name.en);
            }
            for &v in look.steps {
                let Kind::Int { min, max, .. } = live::def(look.id).kind else { panic!("a share or a level") };
                assert!((min..=max).contains(&v), "{} {v}", look.name.en);
            }
        }
    }

    #[test]
    fn live_menu_keys_open_page_cursor() {
        let _g = guard();
        close();
        handle(K_DOWN);
        assert_eq!(cursor(), 0, "closed menu ignores keys");
        handle(K_TOGGLE);
        assert!(is_open());
        assert!(victory_hle::modules::gameinput::MENU_OPEN.load(Relaxed), "the title does not get the keys");
        assert_eq!(page(), Page::Quality, "QUALITY is the first page");
        handle(K_UP);
        assert_eq!(cursor(), QUALITY_ROWS - 1, "up from the top wraps");
        handle(K_TAB);
        assert_eq!(page(), Page::Status);
        handle(K_TAB);
        assert_eq!(page(), Page::Developer);
        let rows = row_count(Page::Developer);
        assert_eq!(items().0[0], Item::Header(G_WAITS));
        handle(K_ENTER);
        assert!(row_count(Page::Developer) > rows, "enter on a header opens the group");
        handle(K_ENTER);
        assert_eq!(row_count(Page::Developer), rows);
        handle(K_TAB);
        assert_eq!(page(), Page::Quality);
        handle(K_TOGGLE);
        assert!(!is_open() && !victory_hle::modules::gameinput::MENU_OPEN.load(Relaxed));
        close();
    }

    #[test]
    fn live_menu_undo_keeps_what_the_run_started_with() {
        let _g = guard();
        live::undo_menu();
        let (started, touched) = (Id::ReadsHere, LOOKS[0].id);
        live::request(started, 1, Source::Env).unwrap();
        live::frame_boundary();
        let before = live::int(touched);
        for v in [LOOKS[0].balanced, LOOKS[0].potato] {
            live::request(touched, v, Source::Menu).unwrap();
            live::frame_boundary();
        }
        assert_eq!(live::undo_menu(), 1);
        live::frame_boundary();
        assert_eq!((live::int(touched), live::int(started)), (before, 1));
        live::request(started, 0, Source::Code).unwrap();
        live::frame_boundary();
        assert_eq!(live::undo_menu(), 0);
    }

    #[test]
    fn live_menu_presets_set_every_row() {
        let _g = guard();
        close();
        handle(K_TOGGLE);
        assert_eq!(preset(), Some(2), "a run starts with the console's picture");
        handle(K_LEFT);
        live::frame_boundary();
        assert_eq!(preset(), Some(1));
        handle(K_LEFT);
        live::frame_boundary();
        assert_eq!(preset(), Some(0));
        assert!(LOOKS.iter().all(|l| live::int(l.id) == l.potato));
        live::request(Id::LookTraffic, 100, Source::Menu).unwrap();
        live::frame_boundary();
        assert_eq!(preset(), None);
        handle(K_RIGHT);
        live::frame_boundary();
        assert_eq!(preset(), Some(2));
        assert!(LOOKS.iter().all(|l| live::is_default(l.id)));
        close();
    }

    #[test]
    fn live_menu_language_is_a_choice_that_undo_leaves() {
        let _g = guard();
        close();
        live::undo_menu();
        handle(K_TOGGLE);
        CURSOR.store(QUALITY_ROWS - 1, Relaxed);
        for language in [2, 1] {
            handle(K_RIGHT);
            live::frame_boundary();
            assert_eq!((live::int(Id::MenuLanguage), turkish()), (language, language == 1));
        }
        assert_eq!(live::source(Id::MenuLanguage), Source::Menu, "so the file is written");
        assert_eq!(live::undo_menu(), 0);
        close();
    }

    #[test]
    fn live_menu_changes_switch_at_frame_boundary() {
        let _g = guard();
        close();
        handle(K_TOGGLE);
        select(Id::CoalesceMetWaits);
        let before = live::int(Id::CoalesceMetWaits);
        handle(K_RIGHT);
        assert_eq!(live::int(Id::CoalesceMetWaits), before, "waits for the frame boundary");
        live::frame_boundary();
        assert_eq!(live::int(Id::CoalesceMetWaits), 1 - before);
        assert_eq!(live::source(Id::CoalesceMetWaits), Source::Menu);
        assert!(wants_draw());
        assert!(TOAST.lock().unwrap().line.as_str().starts_with("Merge met waits: "));
        handle(K_LEFT);
        live::frame_boundary();
        assert_eq!(live::int(Id::CoalesceMetWaits), before);

        select(Id::AsyncRingDepth);
        let depth = live::int(Id::AsyncRingDepth);
        handle(K_LEFT);
        live::frame_boundary();
        assert_eq!(live::int(Id::AsyncRingDepth), depth, "restart switch is refused");
        assert!(TOAST.lock().unwrap().line.as_str().ends_with("needs a restart"));
        close();
    }

    /// Every live switch moves one menu step and back.
    #[test]
    fn live_menu_flip_every_switch() {
        let _g = guard();
        let mut flipped = 0;
        for d in DEFS.iter().filter(|d| !d.startup_only) {
            let before = live::int(d.id);
            let mut next = step_value(d.kind, before, 1);
            if next == before {
                next = step_value(d.kind, before, -1);
            }
            assert_ne!(next, before, "{} has no step", d.name);
            live::request(d.id, next, Source::Menu).unwrap();
            live::frame_boundary();
            assert_eq!(live::int(d.id), next, "{}", d.name);
            live::request(d.id, before, Source::Menu).unwrap();
            live::frame_boundary();
            assert_eq!(live::int(d.id), before, "{}", d.name);
            flipped += 1;
        }
        assert_eq!(flipped, live::COUNT - 5);
    }

    #[test]
    fn live_menu_step_values() {
        let int = Kind::Int { default: 6, min: 1, max: 6, step: 1, trim: true, clamp: true };
        assert_eq!(step_value(int, 6, 1), 6);
        assert_eq!(step_value(int, 6, -1), 5);
        assert_eq!(step_value(int, 1, -1), 1);
        let b = Kind::Bool { default_on: true };
        assert_eq!(step_value(b, 1, 1), 0);
        assert_eq!(step_value(b, 0, -1), 1);
        assert_eq!(nearest(FAR, 60), 2);
        assert_eq!(limit(99.0).0.en, "Limit: graphics card");
        assert_eq!(limit(40.0).0.en, "Limit: processor");
    }

    #[test]
    fn live_menu_timing_averages_and_top_causes() {
        let mut st = Stats::new();
        st.start_ms = 1;
        for _ in 0..4 {
            st.sum[W_WALL] += 100.0;
            st.frames += 1;
        }
        st.cause_name[0] = "label_wait";
        st.cause_sum[0] = (8, 400.0);
        st.cause_name[1] = "submit";
        st.cause_sum[1] = (4, 40.0);
        st.causes = 2;
        st.roll(2000);
        assert_eq!(st.avg[W_WALL], 100.0);
        assert_eq!(st.top_n, 2);
        assert_eq!(st.top[0], ("label_wait", 2.0, 100.0));
        assert_eq!(st.top[1].0, "submit");
        assert_eq!(st.causes, 0);
    }

    fn draw_page(p: u8, out: &mut Vec<HudQuad>, w: u32, h: u32) -> [f32; 4] {
        PAGE.store(p, Relaxed);
        out.clear();
        draw(&mut QuadWriter { out }, w, h, &SOME)
    }

    const RESOLUTIONS: [(u32, u32); 3] = [(1280, 720), (1920, 1080), (2560, 1440)];

    #[test]
    fn live_menu_draws_inside_screen_and_off_centre() {
        let _g = guard();
        close();
        handle(K_TOGGLE);
        let mut out = quads();
        for (w, h) in RESOLUTIONS {
            for language in [1, 2] {
                live::set_for_test(Id::MenuLanguage, language);
                for collapsed in [COLLAPSED_DEFAULT, 0] {
                    COLLAPSED.store(collapsed, Relaxed);
                    for p in 0..3u8 {
                        for cur in [0usize, 7, 40] {
                            CURSOR.store(cur, Relaxed);
                            let b = draw_page(p, &mut out, w, h);
                            let tag = format!("{w}x{h} page {p} cursor {cur} collapsed {collapsed} language {language}");
                            assert!(!out.is_empty() && out.len() < super::super::MAX_QUADS, "{tag}: {}", out.len());
                            assert!(b[0] > w as f32 * 0.5, "{tag} covers the centre: {b:?}");
                            assert!(b[2] <= w as f32 && b[3] <= h as f32 && b[1] >= 0.0, "{tag} off screen: {b:?}");
                            for q in &out {
                                let r = q.rect;
                                assert!(r[0] >= b[0] - 1.0 && r[2] <= b[2] + 1.0, "{tag} quad outside: {r:?}");
                                assert!(r[1] >= b[1] - 1.0 && r[3] <= b[3] + 1.0, "{tag} quad outside: {r:?}");
                            }
                        }
                    }
                }
            }
        }
        close();
    }

    #[test]
    fn live_menu_closed_draws_nothing() {
        let _g = guard();
        close();
        assert!(!wants_draw());
        let mut out = quads();
        for (w, h) in RESOLUTIONS {
            assert!(draw_all(&mut QuadWriter { out: &mut out }, w, h, &SOME).is_none());
            assert!(out.is_empty(), "closed menu drew {} quads", out.len());
        }
    }

    #[test]
    fn live_menu_toast_top_centre_then_gone() {
        let _g = guard();
        close();
        handle(K_TOGGLE);
        handle(K_MARK);
        handle(K_TOGGLE);
        assert!(!is_open() && wants_draw(), "a toast draws while the menu is closed");
        assert!(TOAST.lock().unwrap().line.as_str().starts_with("Marked frame "));
        let mut out = quads();
        for (w, h) in RESOLUTIONS {
            out.clear();
            let b = draw_all(&mut QuadWriter { out: &mut out }, w, h, &SOME).expect("toast");
            let cx = w as f32 * 0.5;
            assert!(b[0] < cx && b[2] > cx && b[1] >= 0.0 && b[3] < h as f32 * 0.2, "{w}x{h}: {b:?}");
            assert!(!out.is_empty());
        }
        TOAST_UNTIL.store(1, Relaxed);
        out.clear();
        assert!(draw_all(&mut QuadWriter { out: &mut out }, 1920, 1080, &SOME).is_none());
        assert!(out.is_empty() && !wants_draw(), "an expired toast clears itself");
        close();
    }

    #[test]
    fn live_menu_notice_of_a_single_shader() {
        let n = Notice { done: AtomicU64::new(0), until: AtomicU64::new(0) };
        assert!(!n.look([0, 0], 100));
        assert!(n.look([1, 0], 200), "one in work");
        assert!(n.look([0, 1], 300), "just done");
        assert!(n.look([0, 1], 299 + NOTICE_MS) && !n.look([0, 1], 300 + NOTICE_MS), "then it goes");
        assert_eq!(n.until.load(Relaxed), 0);
        assert!(n.look([0, 2], 9000), "made between two frames");

        let mut out = quads();
        let [a, b] = [0, 1].map(|row| {
            out.clear();
            let b = n.draw(&mut QuadWriter { out: &mut out }, 1920, 1080, row, 3);
            assert!(!out.is_empty() && b[0] < 960.0 && b[2] > 960.0);
            b
        });
        assert!(a[3] <= b[1], "the second line is under the first: {a:?} {b:?}");
    }

    /// Every page as the HUD would draw it, as `menu-<page>.bgra` (640 wide
    /// panel, raw) in the folder `OLDWOLF_MENU_SHOTS` names.
    #[test]
    fn live_menu_pictures() {
        let Some(dir) = std::env::var_os("OLDWOLF_MENU_SHOTS").map(std::path::PathBuf::from) else { return };
        let _g = guard();
        close();
        handle(K_TOGGLE);
        for i in 0..150 {
            let ms = 58.0 + (i % 13) as f32 + if i % 40 == 0 { 45.0 } else { 0.0 };
            note_frame(ms, &FrameBreakdownMs { render_gpu: 52.3, ..Default::default() });
        }
        STATS.lock().unwrap().avg = [61.8, 20.0, 5.0, 52.3, 0.0];
        LOOKS.iter().take(3).for_each(|l| live::request(l.id, l.balanced, Source::Menu).unwrap());
        live::frame_boundary();
        *CHANGE.lock().unwrap() = Some(Change { name: LOOKS[1].name, value: None, before: 61.8, at_ms: 0, after: 57.4 });
        let (w, h) = (720i32, 1080i32);
        let mut out = quads();
        for (name, p, cur, collapsed) in [("quality", 0, 2, 0xFF), ("status", 1, 0, 0xFF), ("developer", 2, 4, 0xF7)] {
            CURSOR.store(cur, Relaxed);
            COLLAPSED.store(collapsed, Relaxed);
            draw_page(p, &mut out, 1920, 1080);
            let mut picture = vec![0u8; (w * h * 4) as usize];
            super::super::rasterize_quads_bgra(&out, 1920 - w, 0, w, h, &mut picture);
            std::fs::write(dir.join(format!("menu-{name}.bgra")), picture).unwrap();
        }
        live::reset_all(Source::Menu);
        live::frame_boundary();
        close();
    }

    /// Measured CPU per frame. Closed: frame feed + key poll + draw check.
    /// Open: one menu layout per page at 1920x1080.
    #[test]
    fn live_menu_cpu_cost() {
        let _g = guard();
        close();
        let bd = FrameBreakdownMs { render_gpu: 400.0, submit_wait: 300.0, record: 500.0, ..Default::default() };
        let mut out = quads();
        let n = 20_000;
        let t = Instant::now();
        for _ in 0..n {
            note_frame(900.0, &bd);
            poll_keys(true);
            std::hint::black_box(draw_all(&mut QuadWriter { out: &mut out }, 1920, 1080, &SOME));
        }
        let closed_us = t.elapsed().as_secs_f64() * 1e6 / f64::from(n);
        assert!(out.is_empty());
        KEY_DOWN.store(0, Relaxed);
        handle(K_TOGGLE);
        let mut open = [(0.0f64, 0usize); 3];
        for (p, slot) in open.iter_mut().enumerate() {
            let t = Instant::now();
            for _ in 0..500 {
                draw_page(p as u8, &mut out, 1920, 1080);
            }
            *slot = (t.elapsed().as_secs_f64() * 1e6 / 500.0, out.len());
        }
        println!("live menu cpu | closed_us_per_frame={closed_us:.3} open (us, quads) quality, status, developer: {open:.1?}");
        assert!(closed_us < 100.0, "closed menu costs {closed_us} us/frame");
        close();
    }
}
