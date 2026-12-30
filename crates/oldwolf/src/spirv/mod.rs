//! Console shader code to Vulkan SPIR-V for the RX 580: the translator's
//! front end (decode, SSA, per-lane structure, resources), then SPIR-V made
//! here, wave64 as the console runs it, buffers by device address.

mod precompile_pack;
pub mod cfg;
pub mod lower;
pub(crate) mod live_graphics;
pub mod mesh;
pub mod probe;
pub mod rect;
#[cfg(test)]
mod tests;
// owstamp:skip-begin owstamp:skip-v2-begin
#[path = "../spirv_cse.rs"]
pub(crate) mod cse;
#[cfg(test)]
#[path = "../spirv_cpu_vm.rs"]
mod cpu_vm;
#[cfg(test)]
#[path = "../taa_tile_tests.rs"]
mod taa_tile_tests;
#[cfg(test)]
#[path = "../edge_loops.rs"]
mod edge_loops;
// owstamp:skip-end owstamp:skip-v2-end
pub mod words;
pub(crate) mod validation;

use std::path::Path;

use anyhow::{Context, Result, anyhow};

// owstamp:skip-begin (build.rs leaves this region out of the compiler stamp)
/// Title memory by address (`OLDWOLF_TITLE_MEMORY`, `crate::title_memory`):
/// while set on this thread, a title address that a program uses as a raw
/// pointer (a ray-tracing structure named by memory, an untracked global
/// load / store / atomic) goes through the host's page directory: 64 KiB
/// pages, one device address each, 0 = no copy (reads 0, the page number
/// is noted for the host). Programs made so are cached as `<key>.tmem.owc`.
pub(crate) mod title_memory_layout {
    /// Directory entries (u64 device addresses), one per 64 KiB page; the
    /// last is never filled (addresses past the directory read it).
    pub const PAGES: u32 = 1 << 21;
    /// Dwords of the fault buffer: dword 0 a sink, then page numbers at
    /// `page % (FAULTS - 1) + 1`.
    pub const FAULTS: u32 = 4096;
    /// OW-RTMEMORY counters after the notes: accesses past the directory,
    /// and BVH node fetches through it. The buffer holds `FAULTS + 2` dwords.
    pub const OUTSIDE_DWORD: u32 = FAULTS;
    pub const FETCH_DWORD: u32 = FAULTS + 1;
    /// Bytes from the end of the records buffer's read-guard page of the
    /// directory's and the fault buffer's device addresses.
    pub const DIRECTORY_FROM_END: u64 = 16;
    pub const FAULTS_FROM_END: u64 = 24;
    // owstamp:skip-v2-begin
    /// Dword of the records, one no record uses: which pixel waves mark the
    /// images they sample.
    pub const MARK_PHASE_DWORD: u32 = 7;
    // owstamp:skip-v2-end
}

thread_local! {
    static WAVE_SECTIONS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whole-wave sections (HLSL wave reductions) become subgroup operations
/// over the active lanes. Without it the console's lane steps run as they
/// are and read lanes that may not be running: an undefined result.
pub(crate) fn wave_sections() -> bool {
    WAVE_SECTIONS.with(std::cell::Cell::get)
}

pub(crate) fn with_wave_sections<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let old = WAVE_SECTIONS.with(|c| c.replace(on));
    let r = f();
    WAVE_SECTIONS.with(|c| c.set(old));
    r
}

thread_local! {
    static TITLE_MEMORY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) fn title_memory() -> bool {
    TITLE_MEMORY.with(std::cell::Cell::get)
}

pub(crate) fn with_title_memory<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let old = TITLE_MEMORY.with(|c| c.replace(on));
    let r = f();
    TITLE_MEMORY.with(|c| c.set(old));
    r
}

thread_local! {
    static BVH_MISS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Ray-tracing node tests that always miss (`OLDWOLF_BVH_MISS_KEYS`, cached as
/// `<key>.miss.owc`): a box gives no children, a leaf no hit, so every ray of
/// the program ends unoccluded. The no-ray-tracing path of other runtimes.
pub(crate) fn bvh_miss() -> bool {
    BVH_MISS.with(std::cell::Cell::get)
}

pub(crate) fn with_bvh_miss<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let old = BVH_MISS.with(|c| c.replace(on));
    let r = f();
    BVH_MISS.with(|c| c.set(old));
    r
}

thread_local! {
    static PS_LOOP_GUARD: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// `OLDWOLF_PS_LOOP_GUARD_KEYS` (`direct::bindless`): while non-zero on this
/// thread, EVERY loop of a pixel shader gets the waterfall turn counter and
/// leaves through its own exit after this many turns
/// (`lower::inst::guard_waterfall_loop`). For loops whose trip count comes
/// from title data: PS_AlphaPrepass 629743ca's cascade search runs while
/// `i < cb[1836] - 1`, unbounded when the count is 0 (fps26/fps29 TDR).
/// The PC build of the same shader stops that search at 256 turns.
pub(crate) fn ps_loop_guard() -> u32 {
    PS_LOOP_GUARD.with(std::cell::Cell::get)
}

pub(crate) fn with_ps_loop_guard<R>(turns: u32, f: impl FnOnce() -> R) -> R {
    let old = PS_LOOP_GUARD.with(|c| c.replace(turns));
    let r = f();
    PS_LOOP_GUARD.with(|c| c.set(old));
    r
}

#[path = "../spirv_layers.rs"]
pub(crate) mod layers;

thread_local! {
    // The unit tests run on either translation: OLDWOLF_SPIRV_V2_TESTS=1.
    static V2: std::cell::Cell<bool> = std::cell::Cell::new(cfg!(test) && std::env::var_os("OLDWOLF_SPIRV_V2_TESTS").is_some());
}

/// The second translation (`OLDWOLF_SPIRV_V2`, cached as `<key>.v2.owc`):
/// control flow laid out from the dominator tree (`layers`) in place of flag
/// mode, and only the register values that some lane still reads.
pub(crate) fn v2() -> bool {
    V2.with(std::cell::Cell::get)
}

/// `OLDWOLF_SPIRV_V2_OFF=waves,thin,own,reads,mul,bools`: the second translation without
/// some of its parts, to tell which one a difference comes from.
pub(crate) fn v2_part(name: &str) -> bool {
    static OFF: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    v2() && !OFF
        .get_or_init(|| std::env::var("OLDWOLF_SPIRV_V2_OFF").unwrap_or_default())
        .split(',')
        .any(|part| part == name)
}

pub(crate) fn with_v2<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let old = V2.with(|c| c.replace(on));
    let r = f();
    V2.with(|c| c.set(old));
    r
}

thread_local! {
    static MESH_NOTE: std::cell::RefCell<(bool, String)> = const { std::cell::RefCell::new((false, String::new())) };
}

/// Whether this thread keeps why a mesh program has no vertex path.
pub(crate) fn note_meshes(on: bool) {
    MESH_NOTE.with(|note| note.borrow_mut().0 = on);
}

pub(crate) fn note_mesh(why: impl FnOnce() -> String) {
    if MESH_NOTE.with(|note| note.borrow().0) {
        let why = why();
        MESH_NOTE.with(|note| note.borrow_mut().1 = why);
    }
}

pub(crate) fn take_mesh_note() -> String {
    MESH_NOTE.with(|note| std::mem::take(&mut note.borrow_mut().1))
}

#[cfg(test)]
thread_local! {
    static REPLAY_ONLY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
pub(crate) fn replay_only() -> bool {
    REPLAY_ONLY.with(std::cell::Cell::get)
}

/// Mesh programs as their compute replay, whether or not they have a vertex path.
#[cfg(test)]
pub(crate) fn with_replay_only<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let old = REPLAY_ONLY.with(|c| c.replace(on));
    let r = f();
    REPLAY_ONLY.with(|c| c.set(old));
    r
}
// owstamp:skip-v2-begin
pub(crate) fn pic_cmp_class_bits() -> bool {
    victory_shader::pic_cmp_class_bits()
}

pub(crate) fn with_pic_cmp_class_bits<R>(on: bool, f: impl FnOnce() -> R) -> R {
    victory_shader::with_pic_cmp_class_bits(on, f)
}

#[cfg(test)]
pub(crate) fn pic_movrel_span() -> bool {
    victory_shader::pic_movrel_span()
}

pub(crate) fn with_pic_movrel_span<R>(on: bool, f: impl FnOnce() -> R) -> R {
    victory_shader::with_pic_movrel_span(on, f)
}

thread_local! {
    static FAST_LOWER: std::cell::Cell<bool> = std::cell::Cell::new(cfg!(test) && std::env::var_os("OLDWOLF_SPIRV_FAST_TESTS").is_some());
}

/// Leaner SPIR-V lowering (`OLDWOLF_SPIRV_FAST`, cached as `*.fast.owc`):
/// avoids amdvlk/LLVM instruction blowups (unordered float compare negation,
/// Polaris native saturating float-to-int conversions, FMin/FMax finite clamps,
/// shared cube-face prep, deduplicated dynamic image usage marks, native
/// subgroup DPP/quad shuffles, and whole-wave sections).
pub(crate) fn fast_lower() -> bool {
    FAST_LOWER.with(std::cell::Cell::get)
}

/// `OLDWOLF_SPIRV_FAST_OFF=unord,cvt,finite,cube,mark,dpp,wave`: disable
/// individual parts of `fast_lower()` for A/B bisection.
pub(crate) fn fast_part(name: &str) -> bool {
    static OFF: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    if name == "v4" && crate::programs::v4() { return true; }
    fast_lower()
        && !OFF
            .get_or_init(|| std::env::var("OLDWOLF_SPIRV_FAST_OFF").unwrap_or_default())
            .split(',')
            .any(|part| part == name)
}

pub(crate) fn with_fast_lower<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let old = FAST_LOWER.with(|c| c.replace(on));
    let r = f();
    FAST_LOWER.with(|c| c.set(old));
    r
}

thread_local! {
    static ROOT_WINDOWS: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

/// Whether root buffers are read as windows of set 1 under `fast_part("v4")`.
pub(crate) fn root_windows() -> bool {
    ROOT_WINDOWS.with(std::cell::Cell::get)
}

pub(crate) fn with_root_windows<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let old = ROOT_WINDOWS.with(|c| c.replace(on));
    let r = f();
    ROOT_WINDOWS.with(|c| c.set(old));
    r
}
// owstamp:skip-v2-end

// owstamp:skip-end
pub(crate) fn lean_compute() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("OLDWOLF_SPIRV_LEAN").is_some_and(|value| value == "1"))
}

pub(crate) fn prune_compute_cfg() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    lean_compute()
        && *ENABLED.get_or_init(|| std::env::var_os("OLDWOLF_SPIRV_PRUNE_CFG").is_some_and(|v| v == "1"))
}

pub(crate) fn repair_gaps() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_SHADER_GAP_REPAIRS").is_none_or(|v| v != "0"))
}

/// `OLDWOLF_HELPER_OWN=1`/`0`: pixel-shader helper lanes read their own value in
/// `v_readfirstlane_b32` (waterfall loops end for them). Default: on only without
/// the waterfall guard, which already ends those loops; with it, AMD's compiler
/// crashes on heavy guarded shaders (amdvlk64+0x21c1624, 12-16: d4ddd754 and 9
/// more compile only with it off). Translation-time switch.
pub(crate) fn helper_own() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var_os("OLDWOLF_HELPER_OWN") {
        Some(v) => v != "0",
        None => !ps_waterfall_guard(),
    })
}

/// `OLDWOLF_WATERFALL_FLATTEN=0` turns off: proven descriptor waterfall loops
/// (`res.waterfall`) take each lane's own `NonUniform` descriptor in one pass
/// instead of keeping the console's `v_readfirstlane` loop (fixes Polaris WQM
/// infinite-loop TDR in mesh G-buffer pixel shaders). Translation-time switch.
pub(crate) fn waterfall_flatten() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_WATERFALL_FLATTEN").is_none_or(|v| v != "0"))
}

/// `OLDWOLF_PS_WATERFALL_GUARD=0` turns off: pixel shader loops that hold
/// `v_readfirstlane` get a turn counter and leave the shader after 1024 turns
/// (`lower::inst::guard_waterfall_loop`). Translation-time switch.
pub(crate) fn ps_waterfall_guard() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_PS_WATERFALL_GUARD").is_none_or(|v| v != "0"))
}

/// `OLDWOLF_WATERFALL_GUARD_KEYS=<file>`: lines `<32 hex key> [flat]` of pixel
/// shaders to load as their guarded re-translation (`<key>.wfg.owc`) instead
/// of the cached unguarded one. `flat`: keep waterfall flattening on for it
/// (already flattened, still holds loops); otherwise the console loop form the
/// title ran so far is kept and only bounded. `None`: not listed.
pub(crate) fn waterfall_guard_key(hash: &str) -> Option<bool> {
    static KEYS: std::sync::OnceLock<std::collections::HashMap<String, bool>> = std::sync::OnceLock::new();
    let keys = KEYS.get_or_init(|| {
        let Some(path) = std::env::var_os("OLDWOLF_WATERFALL_GUARD_KEYS").filter(|v| !v.is_empty() && v != "0") else {
            return Default::default();
        };
        let text = std::fs::read_to_string(&path).unwrap_or_default();
        let keys: std::collections::HashMap<String, bool> = text.lines().filter_map(|line| {
            let mut it = line.split_whitespace();
            let key = it.next()?.to_ascii_lowercase();
            (key.len() == 32).then(|| (key, it.next() == Some("flat")))
        }).collect();
        eprintln!("oldwolf waterfall guard keys | file={} keys={}", std::path::Path::new(&path).display(), keys.len());
        keys
    });
    keys.get(hash.get(..32)?).copied()
}

pub(crate) fn world_loop_limit(hash: &str) -> u32 {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("OLDWOLF_BOUND_WORLD_LOOPS").is_none_or(|v| v != "0")) {
        return 0;
    }
    match hash.get(..16) {
        Some("b538852f58c99307") => 512,
        Some("fdd56d97a806bcca") => 1024,
        // These workgroup-barrier-free compute programs appeared at the
        // final two checkpoints of the frame-2478 timeout.
        Some("55679a0547649d0b" | "89d08e561897d4e5") => 512,
        _ => 0,
    }
}

fn compute_profile() -> u8 {
    u8::from(lean_compute()) + u8::from(prune_compute_cfg())
}

/// `spirv-compile <container> <out.spv>`: one shader, with its binding
/// summary.
pub fn run(input: &Path, output: &Path) -> Result<()> {
    let bytes = std::fs::read(input).with_context(|| format!("read {}", input.display()))?;
    let mut next = 0u32;
    let mut slot = |_: [u32; 4]| {
        next += 1;
        next - 1
    };
    let c = lower::compile(&bytes, &mut slot).map_err(|e| anyhow!(e))?;
    let out: Vec<u8> = c.words.iter().flat_map(|w| w.to_le_bytes()).collect();
    std::fs::write(output, out).with_context(|| format!("write {}", output.display()))?;
    println!(
        "oldwolf spirv | stage={:?} threads={:?} words={} push-dwords={} push={:?} samplers={}",
        c.stage,
        c.threads,
        c.words.len(),
        c.push_dwords,
        c.push,
        c.samplers.len()
    );
    Ok(())
}

/// The shader containers of an SGD5 file (`shaders.rpf`): records found by
/// their marker, raw deflate (layout as `victory-game`'s `sgd5`).
fn sgd5_containers(file: &[u8]) -> impl Iterator<Item = (String, Vec<u8>)> + '_ {
    const MARKER: [u8; 4] = 0x000D_DCE7_u32.to_le_bytes();
    let u32_at = |o: usize| file.get(o..o + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize);
    let mut at = 4;
    std::iter::from_fn(move || {
        while at + 12 <= file.len() {
            if file[at..at + 4] != MARKER {
                at += 1;
                continue;
            }
            let (Some(n), Some(n2), Some(size)) = (u32_at(at - 4), u32_at(at + 4), u32_at(at + 8)) else {
                at += 1;
                continue;
            };
            if n != n2 || n < 12 || size > 64 << 20 || at + n > file.len() {
                at += 1;
                continue;
            }
            let packed = &file[at + 12..at + n];
            let mut state = zlib_rs::Inflate::new(false, 15);
            let mut buf = vec![0u8; size];
            let ok = matches!(
                state.decompress(packed, &mut buf, zlib_rs::InflateFlush::Finish),
                Ok(zlib_rs::Status::StreamEnd)
            ) && state.total_out() as usize == size;
            let marker = at;
            at += n;
            if ok && buf.starts_with(b"DXBC") {
                let name_end = marker.saturating_sub(6);
                let start = file[..name_end].iter().rposition(|b| !b.is_ascii_graphic()).map_or(0, |p| p + 1);
                let name = String::from_utf8_lossy(&file[start..name_end]).into_owned();
                return Some((name, buf));
            }
        }
        None
    })
}

fn word_hash(words: &[u32]) -> blake3::Hash {
    // Like the cache writer, hash the little-endian SPIR-V byte stream.
    let bytes = unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), std::mem::size_of_val(words)) };
    blake3::hash(bytes)
}

// owstamp:skip-begin
/// `wave-census <shaders.rpf> <out.tsv>`: every program whose whole-wave
/// sections leave a value (front end only, nothing is compiled). Columns:
/// key, name, stage, wave size, reductions, prefixes, sections that keep the lane steps.
pub fn wave_census(archive: &Path, out: &Path) -> Result<()> {
    use victory_shader::emit::wave_sections::{Shape, find};
    use victory_shader::native::HwStage;
    let file = std::fs::read(archive)?;
    let mut seen = std::collections::HashSet::new();
    let inputs: Vec<(String, blake3::Hash, Vec<u8>)> = sgd5_containers(&file)
        .map(|(name, bytes)| (name, blake3::hash(&bytes), bytes))
        .filter(|(_, hash, _)| seen.insert(*hash))
        .collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let rows = std::sync::Mutex::new(Vec::<(usize, String)>::new());
    let failed = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..std::thread::available_parallelism().map_or(4, |n| n.get()) {
            scope.spawn(|| loop {
                let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some((name, hash, bytes)) = inputs.get(k) else { break };
                let found = (|| {
                    use victory_shader::{Container, FourCC};
                    let c = Container::parse(bytes).ok()?;
                    let dxil = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC))?;
                    let native = victory_shader::native_programs(dxil.data).ok()?.into_iter()
                        .find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms))?;
                    let p = victory_shader::spill::build(&native).ok()?;
                    Some((native.stage, native.wave64, find(&p)))
                })();
                let Some((stage, wave64, plan)) = found else {
                    failed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    continue;
                };
                let reductions = plan.values.values().filter(|s| matches!(s, Shape::Active(..))).count();
                // owstamp:skip-v2-begin
                let halves = plan.values.values().filter(|s| matches!(s, Shape::ActiveHalf(..))).count();
                if halves > 0 {
                    println!("sum of 16-bit floats | {} {name} sums={halves}", &hash.to_hex()[..32]);
                }
                // owstamp:skip-v2-end
                let prefixes = plan.values.values().filter(|s| matches!(s, Shape::Prefix(..))).count();
                let left = plan.kept;
                if reductions + prefixes + left > 0 {
                    rows.lock().unwrap().push((k, format!("{}\t{name}\t{stage:?}\t{}\t{reductions}\t{prefixes}\t{left}\n",
                        &hash.to_hex()[..32], if wave64 { 64 } else { 32 })));
                }
            });
        }
    });
    let mut rows = rows.into_inner().unwrap();
    rows.sort_unstable();
    std::fs::write(out, rows.iter().map(|r| r.1.as_str()).collect::<String>())?;
    println!("wave census | programs={} with_sections={} not_read={}", inputs.len(), rows.len(), failed.into_inner());
    Ok(())
}
// owstamp:skip-end
/// `spirv-census <dir | shaders.rpf> [filter]`: compiles every container
/// (`*.xbox-dxbc` files of a directory, or the records of an SGD5 file) and
/// counts all gaps per program. `filter` may be `stage:cs` / `stage:vs` /
/// `stage:ps` or a name substring.
pub fn census(dir: &Path, filter: Option<&str>) -> Result<()> {
    use victory_shader::native::HwStage;
    let stage_filter = match filter {
        Some("stage:cs" | "--cs") => Some(HwStage::Cs),
        Some("stage:vs" | "--vs") => Some(HwStage::Vs),
        Some("stage:ps" | "--ps") => Some(HwStage::Ps),
        Some("stage:ms" | "--ms") => Some(HwStage::Ms),
        _ => None,
    };
    let name_filter = if stage_filter.is_some() { None } else { filter };
    let mut inputs: Vec<(String, Vec<u8>)> = Vec::new();
    if dir.is_file() {
        let file = std::fs::read(dir)?;
        inputs = sgd5_containers(&file).collect();
    } else {
        for entry in std::fs::read_dir(dir)? {
            let path = entry?.path();
            let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
            if ext == "xbox-dxbc" || ext == "dxbc" {
                inputs.push((path.display().to_string(), std::fs::read(&path)?));
            }
        }
    }
    let mut seen = std::collections::HashSet::new();
    inputs.retain(|(name, bytes)| name_filter.is_none_or(|f| name.contains(f)) && seen.insert(blake3::hash(bytes)));
    if let Some(want) = stage_filter {
        inputs.retain(|(_, bytes)| lower::peek_stage(bytes) == Some(want));
    }
    eprintln!("census: {} programs", inputs.len());
    use std::sync::{Mutex, atomic::{AtomicUsize, Ordering}};
    // owstamp:skip-begin
    let waves = std::env::var_os("OLDWOLF_CENSUS_WAVES").is_some_and(|v| v == "1");
    // owstamp:skip-end
    let compare = std::env::var_os("OLDWOLF_CENSUS_COMPARE").is_some_and(|v| v == "1");
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let workers = std::thread::available_parallelism().map_or(4, |n| n.get());
    let busy: Vec<Mutex<Option<(usize, std::time::Instant)>>> = (0..workers).map(|_| Mutex::new(None)).collect();
    let results: Mutex<Vec<(usize, Option<HwStage>, Result<usize, Vec<String>>, f64)>> = Mutex::new(Vec::new());
    let finished = std::sync::atomic::AtomicBool::new(false);
    let hashes = Mutex::new(Vec::<(usize, Option<blake3::Hash>, Option<blake3::Hash>)>::new());

    std::thread::scope(|scope| {
        for w in 0..workers {
            let (inputs, next, done, busy, results, hashes) =
                (&inputs, &next, &done, &busy, &results, &hashes);
            scope.spawn(move || loop {
                // owstamp:skip-begin
                WAVE_SECTIONS.with(|c| c.set(waves));
                // owstamp:skip-end
                let k = next.fetch_add(1, Ordering::Relaxed);
                let Some((_, bytes)) = inputs.get(k) else { break };
                let clock = std::time::Instant::now();
                *busy[w].lock().unwrap() = Some((k, clock));
                let mut slot = |_: [u32; 4]| 0u32;
                let mut before = None;
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    if compare {
                        lower::diagnose_mode(bytes, &mut slot, repair_gaps(), Some(&mut before))
                    } else {
                        lower::diagnose(bytes, &mut slot)
                    }
                }));
                if compare {
                    let after = r.as_ref().ok().and_then(|(_, result)| result.as_ref().ok()).map(|c| word_hash(&c.words));
                    hashes.lock().unwrap().push((k, before, after));
                }
                let (stage, res) = match r {
                    Ok((st, Ok(c))) => (st, Ok(c.words.len())),
                    Ok((st, Err(e))) => (st, Err(e)),
                    Err(_) => (None, Err(vec!["panic".to_owned()])),
                };
                *busy[w].lock().unwrap() = None;
                results.lock().unwrap().push((k, stage, res, clock.elapsed().as_secs_f64()));
                let n = done.fetch_add(1, Ordering::Relaxed) + 1;
                if n % 500 == 0 {
                    eprintln!("census: {n}/{}", inputs.len());
                }
            });
        }
        let (inputs, busy, finished) = (&inputs, &busy, &finished);
        scope.spawn(move || {
            let mut reported = std::collections::HashSet::new();
            while !finished.load(Ordering::Relaxed) {
                std::thread::sleep(std::time::Duration::from_millis(500));
                for b in busy {
                    if let Some((k, t)) = *b.lock().unwrap()
                        && t.elapsed().as_secs() >= 10
                        && reported.insert(k)
                    {
                        eprintln!("census: slow (>10 s) {}", inputs[k].0);
                    }
                }
            }
        });
        while done.load(Ordering::Relaxed) < inputs.len() {
            std::thread::sleep(std::time::Duration::from_millis(200));
        }
        finished.store(true, Ordering::Relaxed);
    });
    if compare {
        let mut hashes = hashes.into_inner().unwrap();
        hashes.sort_unstable_by_key(|row| row.0);
        let mut before_all = blake3::Hasher::new();
        let mut after_all = blake3::Hasher::new();
        let (mut identical, mut changed, mut fixed) = (0, 0, 0);
        for (index, before, after) in hashes {
            match (before, after) {
                (Some(before), after) => {
                    before_all.update(before.as_bytes());
                    if let Some(after) = after { after_all.update(after.as_bytes()); }
                    if Some(before) == after {
                        identical += 1;
                    } else {
                        changed += 1;
                        println!("shader hash changed [{}] {before} -> {after:?}", inputs[index].0);
                    }
                }
                (None, Some(_)) => fixed += 1,
                _ => {}
            }
        }
        println!("census hash compare | identical={identical} changed={changed} fixed={fixed} before={} after={}", before_all.finalize(), after_all.finalize());
    }
    let mut all = results.into_inner().unwrap();
    let mut stage_counts: std::collections::BTreeMap<Option<HwStage>, (usize, usize)> = Default::default();
    for &(_, st, ref r, _) in &all {
        let e = stage_counts.entry(st).or_default();
        e.0 += 1;
        if r.is_ok() {
            e.1 += 1;
        }
    }
    print!("stages:");
    for (st, (tot, pass)) in &stage_counts {
        print!(" {:?}={pass}/{tot}", st);
    }
    println!();
    if let Some(want) = stage_filter {
        all.retain(|&(_, st, _, _)| st == Some(want));
    }
    let mut ok = 0usize;
    let mut words = 0usize;
    let total = all.len();
    // gap -> (total programs blocked, programs blocked ONLY by this gap)
    let mut fails: std::collections::BTreeMap<String, (usize, usize)> = Default::default();
    let mut examples: std::collections::BTreeMap<String, String> = Default::default();
    let mut slowest: Vec<(f64, usize)> = Vec::new();
    for (k, _, r, secs) in all {
        slowest.push((secs, k));
        match r {
            Ok(n) => {
                ok += 1;
                words += n;
            }
            Err(gaps) => {
                let mut uniq: Vec<String> = gaps
                    .into_iter()
                    .map(|e| e.split(" (node ").next().unwrap_or(&e).split(" (block ").next().unwrap_or(&e).to_owned())
                    .collect();
                uniq.sort();
                uniq.dedup();
                let solo = usize::from(uniq.len() == 1);
                for key in uniq {
                    examples.entry(key.clone()).or_insert_with(|| inputs[k].0.clone());
                    let e = fails.entry(key).or_default();
                    e.0 += 1;
                    e.1 += solo;
                }
            }
        }
    }
    slowest.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (secs, k) in slowest.iter().take(5) {
        println!("slow {secs:.1} s {}", inputs[*k].0);
    }
    println!("oldwolf spirv census (all gaps) | total={total} ok={ok} words={words}");
    let mut list: Vec<_> = fails.into_iter().collect();
    list.sort_by(|a, b| b.1.0.cmp(&a.1.0).then(b.1.1.cmp(&a.1.1)));
    for (why, (n, solo)) in list.iter().take(80) {
        println!("  {n:6} (solo {solo:4})  {why}  [{}]", examples.get(why).map_or("", |s| s.as_str()));
    }
    Ok(())
}

/// `precompile <dump-dir | shaders.rpf | game-dir>`: offline multi-core
/// shader translation (`.owc` disk cache) and Vulkan compute pipeline warm
/// (`oldwolf-native.vkpso`) across all CPU cores before the game starts.
pub fn precompile(input: &Path) -> Result<()> {
    use std::io::Write;
    use std::sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicUsize, Ordering},
    };
    use ash::vk;
    use crate::direct::bindless;

    let start = std::time::Instant::now();
    let cache_dir = crate::direct::pipeline::shader_cache_directory()?.join("native");
    std::fs::create_dir_all(&cache_dir)
        .with_context(|| format!("create {}", cache_dir.display()))?;

    let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
    let workers = std::env::var("OLDWOLF_PRECOMPILE_JOBS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(cores);
    let translate_only = std::env::var_os("OLDWOLF_PRECOMPILE_TRANSLATE_ONLY").is_some_and(|v| v == "1");
    let driver_only = std::env::var_os("OLDWOLF_PRECOMPILE_DRIVER_ONLY").is_some_and(|v| v == "1");
    anyhow::ensure!(!(translate_only && driver_only), "select only one precompile phase");
    let measure_pipelines = driver_only
        || std::env::var_os("OLDWOLF_PRECOMPILE_TIMINGS").is_some_and(|v| v == "1");
    let (summary, mut computes) = if driver_only {
        let (summary, computes) = precompile_pack::read(&cache_dir, input)?;
        println!(
            "oldwolf precompile start | pretranslated={} programs={} workers={workers} cache={}",
            computes.len(), summary.total, cache_dir.display(),
        );
        (summary, computes)
    } else {
        let packed = input.join("shaders.rpf");
        let archive = if translate_only && packed.is_file() { packed } else { input.to_owned() };
        translate_jobs(&archive, &cache_dir, workers, translate_only || measure_pipelines)?
    };
    if translate_only {
        if input.is_file() || input.join("shaders.rpf").is_file() {
            precompile_pack::write(&cache_dir, input, &summary, &computes)?;
        }
        println!(
            "oldwolf precompile pack | programs={} compute={} elapsed_s={:.3}",
            summary.ok, computes.len(), start.elapsed().as_secs_f64(),
        );
        return Ok(());
    }
    let precompile_pack::Translation { total, ok: t_ok, failed: t_fail, other: t_other } = summary;
    let _ = std::io::stdout().flush();
    // Stage 2: compile every translated compute program into `oldwolf-native.vkpso`.
    let separate_caches =
        std::env::var_os("OLDWOLF_PRECOMPILE_PRIVATE_CACHE").is_some_and(|v| v == "1");
    if separate_caches {
        computes.sort_by_key(|job| std::cmp::Reverse(job.words));
    } else {
        computes.sort_by_key(|job| job.words);
    }
    let p_total = computes.len();
    let mut cache_bytes = 0usize;
    let p_ok = AtomicUsize::new(0);
    let p_cached = AtomicUsize::new(0);
    let p_fail = AtomicUsize::new(0);
    let timings = Mutex::new(Vec::new());
    let pipeline_clock = std::time::Instant::now();

    if p_total > 0 {
        let lock = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(false)
            .open(cache_dir.join("graphics-precompile.lock"))?;
        lock.try_lock().context("pipeline driver precompile is already active for this directory")?;
        let gpu = crate::gpu::Gpu::open()?;
        let (set_layout, layout, _, _, _) = bindless::create_layout(&gpu, bindless::CANONICAL_VIEWS)?;
        let cache_path = cache_dir.join("oldwolf-native.vkpso");
        // On a cold run each worker can use its own Vulkan cache. Merge once
        // after the workers join to keep serialization off the compile path.
        let worker_caches = if separate_caches && !cache_path.is_file() {
            (0..workers)
                .map(|index| {
                    let path = cache_dir.join(".transient").join(index.to_string());
                    crate::pipeline_cache::PipelineCache::open(&gpu, &path)
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        let cache = Arc::new(crate::pipeline_cache::SharedPipelineCache::open(gpu.clone(), cache_path)?);
        let next = AtomicUsize::new(0);
        let done = AtomicUsize::new(0);
        let last_report = Mutex::new(std::time::Instant::now());
        // Bound concurrent giant (>150k word) Vulkan compiles to 2 so peak RAM stays well under 16 GB.
        let giant_gate: (Mutex<usize>, Condvar) = (Mutex::new(0), Condvar::new());
        const GIANT_WORDS: usize = 150_000;
        let max_giants = std::env::var("OLDWOLF_PRECOMPILE_GIANTS").ok().and_then(|s| s.parse().ok()).unwrap_or(2usize).clamp(1, workers);

        std::thread::scope(|scope| {
            for index in 0..workers {
                let worker_cache = worker_caches.get(index).map(|cache| cache.handle);
                let (computes, gpu, cache, next, done, p_ok, p_fail, last_report, giant_gate) = (
                    &computes,
                    &gpu,
                    &cache,
                    &next,
                    &done,
                    &p_ok,
                    &p_fail,
                    &last_report,
                    &giant_gate,
                );
                let timings = &timings;
                let p_cached = &p_cached;
                scope.spawn(move || loop {
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    let Some(job) = computes.get(k) else { break };
                    let is_giant = job.words >= GIANT_WORDS;
                    if is_giant {
                        let (lock, cv) = giant_gate;
                        let mut active = lock.lock().unwrap_or_else(|e| e.into_inner());
                        while *active >= max_giants {
                            active = cv.wait(active).unwrap_or_else(|e| e.into_inner());
                        }
                        *active += 1;
                    }
                    let mut driver_duration = None;
                    let built = job.load_words().and_then(|words| {
                        let d = &gpu.device;
                        let vk_cache = worker_cache.unwrap_or_else(|| cache.handle());
                        let flags = bindless::compute_pipeline_flags();
                        let start = std::time::Instant::now();
                        let outcome = if gpu.pipeline_cache_control && vk_cache != vk::PipelineCache::null() {
                            bindless::create_compute_vk(gpu, layout, vk_cache, words.clone(),
                                flags | vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED)
                                .map(|(pipeline, _)| (pipeline, true)).or_else(|(error, detail)| {
                                    if error == vk::Result::PIPELINE_COMPILE_REQUIRED {
                                        bindless::create_compute_vk(gpu, layout, vk_cache, words, flags)
                                    } else {
                                        Err((error, detail))
                                    }
                                })
                        } else {
                            bindless::create_compute_vk(gpu, layout, vk_cache, words, flags)
                        };
                        driver_duration = measure_pipelines.then(|| start.elapsed());
                        let (pipeline, hit) = outcome.map_err(|(_, error)| error)?;
                        unsafe { d.destroy_pipeline(pipeline, None) };
                        Ok(hit)
                    });
                    if is_giant {
                        let (lock, cv) = giant_gate;
                        let mut active = lock.lock().unwrap_or_else(|e| e.into_inner());
                        *active -= 1;
                        cv.notify_one();
                    }
                    let ok = built.is_ok();
                    match built {
                        Ok(hit) => {
                            p_ok.fetch_add(1, Ordering::Relaxed);
                            if hit {
                                p_cached.fetch_add(1, Ordering::Relaxed);
                            }
                            if worker_cache.is_none() {
                                cache.note_live_result(hit);
                            }
                        }
                        Err(error) => {
                            if let Some(hash) = &job.hash {
                                eprintln!("oldwolf precompile pipeline failed | hash={hash} {error}");
                            }
                            p_fail.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    if measure_pipelines {
                        let mut finished = timings.lock().unwrap_or_else(|e| e.into_inner());
                        let n = done.fetch_add(1, Ordering::Relaxed) + 1;
                        let hash = job.hash.as_deref().map_or("unknown", |hash| &hash[..16]);
                        let driver_ms = match driver_duration {
                            Some(duration) => {
                                finished.push((duration, job.words, hash, ok));
                                format!("{:.3}", duration.as_secs_f64() * 1000.0)
                            }
                            None => "unavailable".to_owned(),
                        };
                        println!(
                            "oldwolf precompile stage=pipeline done={n}/{p_total} left={} hash={hash} words={} ms={driver_ms} ok={ok} pct={}",
                            p_total - n, job.words, 40 + (n * 60) / p_total,
                        );
                        let _ = std::io::stdout().flush();
                        continue;
                    }
                    let n = done.fetch_add(1, Ordering::Relaxed) + 1;
                    if n == p_total || n % 25 == 0 {
                        if let Ok(mut last) = last_report.try_lock()
                            && (n == p_total || last.elapsed() >= std::time::Duration::from_millis(500))
                        {
                            *last = std::time::Instant::now();
                            let pct = 40 + (n * 60) / p_total;
                            println!(
                                "oldwolf precompile stage=pipeline done={n}/{p_total} ok={} fail={} pct={pct}",
                                p_ok.load(Ordering::Relaxed),
                                p_fail.load(Ordering::Relaxed),
                            );
                            let _ = std::io::stdout().flush();
                        }
                    }
                });
            }
        });
        if !worker_caches.is_empty() {
            let sources: Vec<_> = worker_caches.iter().map(|cache| cache.handle).collect();
            unsafe {
                gpu.device.merge_pipeline_caches(cache.handle(), &sources)
            }.context("merge offline compute pipeline caches")?;
        }
        let mut timings = timings.into_inner().unwrap_or_else(|e| e.into_inner());
        timings.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.2.cmp(b.2)));
        for (i, (duration, words, hash, ok)) in timings.iter().take(10).enumerate() {
            println!(
                "oldwolf precompile slow pipeline | rank={} hash={hash} words={words} ms={:.3} ok={ok}",
                i + 1,
                duration.as_secs_f64() * 1000.0,
            );
        }
        cache_bytes = cache.save()?;
        unsafe {
            gpu.device.destroy_pipeline_layout(layout, None);
            gpu.device.destroy_descriptor_set_layout(set_layout, None);
        }
    }

    if measure_pipelines {
        println!("oldwolf precompile pipeline elapsed_s={:.3}", pipeline_clock.elapsed().as_secs_f64());
    }
    let cached = p_cached.load(Ordering::Relaxed);
    let built = p_ok.load(Ordering::Relaxed).saturating_sub(cached);
    let driver_failed = p_fail.load(Ordering::Relaxed);
    println!(
        "oldwolf precompile done | translated={t_ok}/{total} fail={t_fail} other_stage={t_other} compute_pso={}/{p_total} built={built} cached={cached} driver_failed={driver_failed} cache_bytes={cache_bytes} elapsed_s={:.1}",
        p_ok.load(Ordering::Relaxed),
        start.elapsed().as_secs_f64()
    );
    let _ = std::io::stdout().flush();
    anyhow::ensure!(!driver_only || p_fail.load(Ordering::Relaxed) == 0, "packaged compute pipeline build failed");
    Ok(())
}

fn translate_jobs(
    input: &Path,
    cache_dir: &Path,
    workers: usize,
    hash_jobs: bool,
) -> Result<(precompile_pack::Translation, Vec<precompile_pack::ComputeJob>)> {
    use std::io::Write;
    use std::sync::{Mutex, atomic::{AtomicUsize, Ordering}};
    use crate::direct::bindless::Prepared;
    let mut containers: Vec<Vec<u8>> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    // OLDWOLF_PRECOMPILE_KEYS=<file>: translate only the programs whose
    // container hash (first 32 hex digits, the `.owc` name) the file lists,
    // one per line (text after the key is ignored).
    let only: Option<std::collections::HashSet<String>> = std::env::var_os("OLDWOLF_PRECOMPILE_KEYS")
        .map(|path| -> Result<_> {
            let text = std::fs::read_to_string(&path)
                .with_context(|| format!("read {}", std::path::Path::new(&path).display()))?;
            Ok(text
                .lines()
                .filter_map(|l| l.split_whitespace().next())
                .filter(|k| k.len() >= 32)
                .map(|k| k[..32].to_ascii_lowercase())
                .collect())
        })
        .transpose()?;
    let mut push_unique = |bytes: Vec<u8>| {
        let hash = blake3::hash(&bytes);
        if only.as_ref().is_some_and(|keys| !keys.contains(&hash.to_hex()[..32])) {
            return;
        }
        if seen.insert(hash) {
            containers.push(bytes);
        }
    };

    if input.is_file() {
        let ext = input.extension().and_then(|e| e.to_str()).unwrap_or("");
        let data = std::fs::read(input).with_context(|| format!("read {}", input.display()))?;
        if ext == "xbox-dxbc" || ext == "dxbc" {
            push_unique(data);
        } else {
            for (_, bytes) in sgd5_containers(&data) {
                push_unique(bytes);
            }
        }
    } else if input.is_dir() {
        let mut found_files = false;
        for entry in std::fs::read_dir(input).with_context(|| format!("read {}", input.display()))? {
            let path = entry?.path();
            let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
            if ext == "xbox-dxbc" || ext == "dxbc" {
                found_files = true;
                push_unique(std::fs::read(&path).with_context(|| format!("read {}", path.display()))?);
            }
        }
        if !found_files {
            let rpf = input.join("shaders.rpf");
            anyhow::ensure!(
                rpf.is_file(),
                "no .xbox-dxbc files or shaders.rpf found in {}",
                input.display()
            );
            let data = std::fs::read(&rpf).with_context(|| format!("read {}", rpf.display()))?;
            for (_, bytes) in sgd5_containers(&data) {
                push_unique(bytes);
            }
        }
    } else {
        anyhow::bail!("precompile input does not exist: {}", input.display());
    }

    let total = containers.len();

    println!(
        "oldwolf precompile start | programs={total} workers={workers} cache={}",
        cache_dir.display()
    );
    let _ = std::io::stdout().flush();

    // Stage 1: translate every unique container to disk-backed `.owc` across all cores.
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let ok = AtomicUsize::new(0);
    let fail = AtomicUsize::new(0);
    let other = AtomicUsize::new(0);
    let compute_list = Mutex::new(Vec::new());

    let last_report = Mutex::new(std::time::Instant::now());

    std::thread::scope(|scope| {
        for _ in 0..workers {
            let (containers, cache_dir, next, done, ok, fail, other, compute_list, last_report) = (
                &containers,
                &cache_dir,
                &next,
                &done,
                &ok,
                &fail,
                &other,
                &compute_list,
                &last_report,
            );
            scope.spawn(move || loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                let Some(bytes) = containers.get(k) else { break };
                let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    Prepared::load_unthrottled(cache_dir, bytes)
                }));
                match res {
                    Ok(Ok(p)) => {
                        ok.fetch_add(1, Ordering::Relaxed);
                        if p.stage == 2 {
                            let hash = hash_jobs.then(|| blake3::hash(bytes).to_hex()[..32].to_owned());
                            compute_list.lock().unwrap_or_else(|e| e.into_inner()).push(precompile_pack::ComputeJob::translated(p, hash));
                        }
                    }
                    Ok(Err(_)) | Err(_) => {
                        if lower::other_stages_only(bytes).is_some() {
                            other.fetch_add(1, Ordering::Relaxed);
                        } else {
                            fail.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
                let n = done.fetch_add(1, Ordering::Relaxed) + 1;
                if n == total || n % 250 == 0 {
                    if let Ok(mut last) = last_report.try_lock()
                        && (n == total || last.elapsed() >= std::time::Duration::from_millis(500))
                    {
                        *last = std::time::Instant::now();
                        let pct = if total == 0 { 40 } else { (n * 40) / total };
                        println!(
                            "oldwolf precompile stage=translate done={n}/{total} ok={} fail={} other_stage={} pct={pct}",
                            ok.load(Ordering::Relaxed),
                            fail.load(Ordering::Relaxed),
                            other.load(Ordering::Relaxed),
                        );
                        let _ = std::io::stdout().flush();
                    }
                }
            });
        }
    });
    drop(containers);
    let t_ok = ok.load(Ordering::Relaxed);
    let t_fail = fail.load(Ordering::Relaxed);
    let t_other = other.load(Ordering::Relaxed);
    println!(
        "oldwolf precompile stage=translate done={total}/{total} ok={t_ok} fail={t_fail} other_stage={t_other} pct=40"
    );
    let _ = std::io::stdout().flush();

    let jobs = compute_list.into_inner().unwrap_or_else(|e| e.into_inner());
    Ok((precompile_pack::Translation { total, ok: t_ok, failed: t_fail, other: t_other }, jobs))
}
