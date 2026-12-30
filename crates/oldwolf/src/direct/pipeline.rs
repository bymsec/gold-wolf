use std::{
    collections::BTreeSet,
    ffi::c_void,
    path::PathBuf,
    ptr,
    sync::{Arc, Mutex},
};

use anyhow::{Context, Result, bail, ensure};
use ash::vk;

use crate::{
    com::{self, HResult, Header, Iid, Ref, Table, This, guid},
    memory::{Buffer, Placement},
    record::{BufferSpan, Recording},
    shader_layout::{ComputeProgram, lut},
};

use super::{
    Command, Device, List,
    descriptors::{Look, Slot, View},
    graphics, held::Held, output, reach::Reach, root, validate_creation,
};

pub(crate) mod native;

const IID: Iid = guid(
    0x765a30f3,
    0xf624,
    0x4c6f,
    [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
);
const LUT: &str = "052a2316a03b9ba112d2721150b811643f58593d8f93bb122c4363b6d74efc28";
const LUT_SPIRV: &str = "1e5e8f09f61cd2cf315f02fbcb7f4334b66e739a6915bb1ce72d3530549939ea";

#[derive(Clone, Copy)]
#[repr(C)]
struct Code {
    data: *const u8,
    bytes: usize,
}

#[repr(C)]
pub(super) struct ComputeDescription {
    root: This,
    shader: Code,
}

#[repr(C)]
pub(super) struct StreamDescription {
    bytes: usize,
    subobjects: *const u8,
}

#[repr(C)]
pub(super) struct Pipeline {
    header: Header,
    inline_packet: [u32; 8],
    device: Ref<Device>,
    program: Program,
    // The shader cache can share programs between different COM signatures.
    pub(super) graphics_root: Option<Ref<root::Signature>>,
    bindings: Mutex<Option<Arc<BoundDispatch>>>,
}

pub(super) struct LutProgram {
    native: ComputeProgram,
    selector: Buffer,
}

static METHODS: Table<24> = {
    let mut table = com::base::<Pipeline, 24, 10>();
    table[7] = parent as *const ();
    Table(table)
};

// SAFETY: this object starts with Header and uses only METHODS.
unsafe impl com::Object for Pipeline {
    const IIDS: &'static [Iid] = &[IID];

    fn matches_table(table: *const *const ()) -> bool {
        table == METHODS.0.as_ptr()
    }
}

enum Program {
    Compute(Arc<LutProgram>),
    /// `OLDWOLF_NATIVE=1`: compiled here (`spirv`), bound through the
    /// shared native set.
    Native(Arc<super::bindless::NativeCompute>),
    NativeGraphics(Arc<graphics::native::NativeGraphics>),
    /// One whose programs are translated at its first draw.
    LateGraphics(Arc<graphics::native::late::LateGraphics>),
    Graphics(Arc<graphics::Program>),
    /// `OLDWOLF_STUB=1`: a shader without a native recipe yet. Creation
    /// succeeds and its dispatches are counted, not run, so the boot can
    /// show what it asks for next (diagnostics only). Why it is one.
    Stub(Arc<str>),
}

/// Whether unknown shaders get [`Program::Stub`] instead of E_NOTIMPL.
pub(super) fn stubbing() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_STUB").is_none_or(|v| v != "0"))
}

static STUB_DISPATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(super) fn wait_for_pending() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_WAIT_PIPELINES").is_none_or(|v| v != "0"))
}

impl Pipeline {
    pub(super) fn binding_shader_name(&self) -> &str {
        match &self.program {
            Program::Native(program) => &program.name,
            Program::NativeGraphics(program) => &program.name,
            Program::LateGraphics(late) => &late.name,
            _ => "<ExecuteIndirect>",
        }
    }

    pub(super) fn is_stub(&self) -> bool {
        self.stub_reason().is_some()
    }

    /// Whether what is drawn with it now is left out, as its programs are still
    /// being made. To be asked after [`Self::native_graphics`] had none.
    pub(super) fn is_late(&self) -> bool {
        matches!(&self.program, Program::LateGraphics(late) if late.failed().is_none())
    }

    /// Why the pipeline is a stub, if it is one.
    pub(super) fn stub_reason(&self) -> Option<&Arc<str>> {
        match &self.program {
            Program::Stub(why) => Some(why),
            Program::LateGraphics(late) => late.failed(),
            _ => None,
        }
    }

    fn compute(&self) -> Result<&Arc<LutProgram>> {
        match &self.program {
            Program::Compute(program) => Ok(program),
            _ => bail!("bound pipeline is not compute"),
        }
    }

    pub(super) fn native_graphics(&self) -> Option<&Arc<graphics::native::NativeGraphics>> {
        match &self.program {
            Program::NativeGraphics(p) => Some(p),
            Program::LateGraphics(late) => late.ready(&self.device),
            _ => None,
        }
    }

    pub(super) fn graphics(&self) -> Result<&Arc<graphics::Program>> {
        match &self.program {
            Program::Graphics(program) => Ok(program),
            _ => bail!("bound pipeline is not graphics"),
        }
    }

    pub(super) unsafe fn from_raw(this: This, device: &Device) -> Result<Option<Ref<Self>>> {
        if this.is_null() {
            return Ok(None);
        }
        let pipeline =
            unsafe { Ref::<Self>::borrow_raw(this) }.context("invalid pipeline object")?;
        ensure!(
            ptr::eq(&*pipeline.device, device),
            "pipeline belongs to another device"
        );
        Ok(Some(pipeline))
    }
}

fn publish(device: Ref<Device>, program: Program, out: *mut This) -> HResult {
    publish_with_root(device, program, None, out)
}

/// A graphics program with the title's root signature: its engine sets that one
/// together with the pipeline, so a native draw has to know it.
///
/// # Safety
/// `root` is null or a live signature of this device.
unsafe fn publish_graphics(device: Ref<Device>, program: graphics::native::late::Found, root: This, out: *mut This) -> HResult {
    use graphics::native::late::Found;
    let root = if crate::title_look::native_draws::active() && !root.is_null() {
        unsafe { Ref::<root::Signature>::borrow_raw(root) }
    } else { None };
    let program = match program {
        Found::Made(program) => Program::NativeGraphics(program),
        Found::Late(late) => Program::LateGraphics(late),
    };
    publish_with_root(device, program, root, out)
}

fn publish_with_root(device: Ref<Device>, program: Program, graphics_root: Option<Ref<root::Signature>>, out: *mut This) -> HResult {
    unsafe {
        output(
            Pipeline {
                header: Header::new(&METHODS),
                inline_packet: [0; 8],
                device,
                program,
                graphics_root,
                bindings: Mutex::new(None),
            },
            out,
        )
    }
}

unsafe extern "system" fn parent(this: This, iid: *const Iid, out: *mut This) -> HResult {
    let pipeline = unsafe { &*this.cast::<Pipeline>() };
    let device = (&*pipeline.device as *const Device).cast_mut().cast();
    unsafe { com::query::<Device>(device, iid, out) }
}

pub(crate) fn shader_directory() -> Result<PathBuf> {
    if let Some(path) = std::env::var_os("OLDWOLF_SHADER_DIR") {
        return Ok(PathBuf::from(path));
    }
    let executable = std::env::current_exe()?;
    Ok(executable
        .parent()
        .and_then(|path| path.parent())
        .context("Oldwolf target directory missing")?
        .join("shader-oracle"))
}

/// Write new profiles beside the legacy cache while continuing to look up shader
/// artifacts in the original directory.
pub(crate) fn shader_cache_directory() -> Result<PathBuf> {
    let base = shader_directory()?;
    let fast = super::bindless::compute_pipeline_flags().contains(vk::PipelineCreateFlags::DISABLE_OPTIMIZATION);
    if crate::spirv::prune_compute_cfg() {
        return Ok(base.join(if fast { "lean-pruned-fast" } else { "lean-pruned" }));
    }
    Ok(match (crate::spirv::lean_compute(), fast) {
        (true, true) => base.join("lean-fast"),
        (true, false) => base.join("lean"),
        (false, true) => base.join("fast"),
        (false, false) => base,
    })
}

pub(crate) fn shader_pipeline_cache(name: &str) -> Result<PathBuf> {
    let directory = shader_cache_directory()?;
    std::fs::create_dir_all(&directory)?;
    Ok(directory.join(name))
}

fn load_lut(device: &Device) -> Result<Arc<LutProgram>> {
    let mut cached = device.lut.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(program) = cached.as_ref() {
        return Ok(program.clone());
    }
    let path = shader_directory()?.join("052a2316a03b9ba1.spv");
    let bytes = std::fs::read(&path).with_context(|| format!("read {}", path.display()))?;
    ensure!(
        blake3::hash(&bytes).to_hex().as_str() == LUT_SPIRV,
        "menu LUT artifact differs from the qualified conversion"
    );
    let native = ComputeProgram::compile(
        device.gpu.clone(),
        &bytes,
        &shader_pipeline_cache("052a2316a03b9ba1.oldwolf-compute.vkpso")?,
        true,
        32,
    )?;
    let selector = Buffer::with_usage(
        &native.gpu,
        128,
        Placement::Mapped,
        vk::BufferUsageFlags::UNIFORM_BUFFER,
    )?;
    let mapped = selector.mapping().context("selector CBV is not mapped")?;
    // Word 5 of this converted shader's selector specifies the byte base of
    // the compact four-slot table. Shader code is identical to the qualified
    // input and sees slot indices 0/1/2/3.
    unsafe { mapped.as_ptr().cast::<u8>().write_bytes(0, 128) };
    let program = Arc::new(LutProgram { native, selector });
    *cached = Some(program.clone());
    Ok(program)
}

unsafe fn create(
    this: This,
    desc: &ComputeDescription,
    iid: *const Iid,
    out: *mut This,
) -> HResult {
    if let Err(hr) = unsafe { validate_creation::<Pipeline>(iid, out) } {
        return hr;
    }
    let Some(device) = (unsafe { Ref::<Device>::borrow_raw(this) }) else {
        return com::INVALID_ARGUMENT;
    };
    if !desc.root.is_null() && !unsafe { root::belongs_to(desc.root, &device) } {
        return com::INVALID_ARGUMENT;
    }
    if desc.shader.data.is_null()
        || desc.shader.bytes == 0
        || desc.shader.bytes > isize::MAX as usize
    {
        return com::INVALID_ARGUMENT;
    }
    let shader = unsafe { std::slice::from_raw_parts(desc.shader.data, desc.shader.bytes) };
    let mut miss = String::new();
    if super::bindless::enabled() {
        match native_program(&device, shader) {
            Ok(program) => {
                if out.is_null() {
                    return com::FALSE;
                }
                return publish(device, Program::Native(program), out);
            }
            Err(why) => {
                static MISSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                let n = MISSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                if n <= 16 || n.is_power_of_two() {
                    println!("oldwolf native compute miss | n={n} | {why}");
                }
                let identity = blake3::hash(shader).as_bytes()[..16].try_into().unwrap();
                unsafe { native::native_miss::compute(desc.root, identity, shader, &[], &why) };
                miss = why.to_string();
            }
        }
    }
    let hash = blake3::hash(shader).to_hex();
    if hash.as_str() != LUT {
        if stubbing() {
            static STUBS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = STUBS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n <= 4 || n.is_power_of_two() {
                println!("oldwolf compute stub | n={n} hash={hash} bytes={}", shader.len());
            }
            if out.is_null() {
                return com::FALSE;
            }
            return publish(device, Program::Stub(format!("cs={} | {miss}", &hash[..16]).into()), out);
        }
        eprintln!("oldwolf compute shader has no prepared recipe | hash={hash}");
        return com::NOT_IMPLEMENTED;
    }
    unsafe { load_pipeline(device, out) }
}

/// The six words the title's compiler puts in front of a program, for the log.
/// They are the same in the archive's container, which has the program's name,
/// and in the one without a name that the title mostly hands over.
fn mark(shader: &[u8]) -> String {
    const NOP: [u8; 2] = [0x80, 0xD5];
    (0..shader.len().saturating_sub(23))
        .step_by(4)
        .map(|at| &shader[at..at + 24])
        .find(|w| w[2..4] == NOP && w[14..16] == NOP)
        .map_or_else(|| "none".into(), |w| w.iter().map(|b| format!("{b:02x}")).collect())
}

#[test]
fn a_programs_mark_is_found_behind_its_header() {
    let mark_of = [
        0x16, 0x25, 0x80, 0xD5, 0x89, 0xAF, 0xFE, 0x03, 0x7F, 0x76, 0x6C, 0x88, 0x19, 0x8A, 0x80, 0xD5, 0x51, 0x73, 0xFE, 0x03,
        0x2B, 0x5D, 0xBF, 0xF5,
    ];
    let shader = [&[0u8; 36][..], &mark_of, &[7; 40]].concat();
    assert_eq!(mark(&shader), "162580d589affe037f766c88198a80d55173fe032b5dbff5");
    assert_eq!([mark(&[0; 80]), mark(&[])], ["none", "none"]);
}

/// The native program for a compute container: one per container for the
/// device, from the disk cache or compiled once.
fn native_program(device: &Device, shader: &[u8]) -> Result<Arc<super::bindless::NativeCompute>, String> {
    let key = *blake3::hash(shader).as_bytes();
    if let Some(known) = device.native.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return known.clone();
    }
    let (layout, noop, ready, shared) = {
        let views = device.views.lock().unwrap_or_else(|e| e.into_inner());
        let b = views.bindless.as_ref().ok_or("native set unavailable")?;
        (b.layout, b.noop_compute, b.push_bytes, b.shared.clone())
    };
    let dir = shader_cache_directory().map_err(|e| e.to_string())?.join("native");
    super::bindless::keep_unlisted(&dir, &blake3::Hash::from_bytes(key).to_hex(), shader);
    let clock = std::time::Instant::now();
    let result = super::bindless::Prepared::load(&dir, shader).and_then(|p| {
        if p.stage != 2 {
            return Err("not a compute program".into());
        }
        if p.push_dwords * 4 > ready {
            return Err(format!("{} push dwords past the native limit", p.push_dwords));
        }
        if !p.samplers.is_empty() {
            super::bindless::sync_constants(device)?;
        }
        let name = blake3::Hash::from_bytes(key).to_hex()[..16].to_owned();
        let ambient_role = super::ambient::role_for(shader, &name);
        if let Some(role) = ambient_role {
            println!("oldwolf ambient hook registered | hash={name} role={role:?}");
        }
        let program = Arc::new(super::bindless::NativeCompute::new(
            &device.gpu,
            layout,
            noop,
            device.pipeline_cache.clone(),
            Some(shared),
            p,
            name,
            ambient_role,
        ));
        super::own_memory::note_program(&program);
        if !crate::pipeline_cache::parallel_title_pipelines() && !crate::pipeline_cache::demand_compute_pso() {
            device.compute_compiler.enqueue(program.clone());
        }
        Ok(program)
    });
    if let Ok(p) = &result {
        println!(
            "oldwolf native compute | hash={} load-ms={:.1} words={} push={} tables={} dynamic={} mark={}",
            &blake3::Hash::from_bytes(key).to_hex()[..16],
            clock.elapsed().as_secs_f64() * 1000.0,
            p.word_count(),
            p.push_dwords,
            p.table_uses.len(),
            p.dynamic_tables,
            mark(shader)
        );
    }
    if crate::pipeline_cache::parallel_title_pipelines() {
        let mut programs = device.native.lock().unwrap_or_else(|e| e.into_inner());
        let installed = programs.entry(key).or_insert(result);
        if !crate::pipeline_cache::demand_compute_pso()
            && let Ok(program) = installed
        {
            device.compute_compiler.enqueue(program.clone());
        }
        return installed.clone();
    }
    device.native.lock().unwrap_or_else(|e| e.into_inner()).insert(key, result.clone());
    result
}

unsafe fn load_pipeline(device: Ref<Device>, out: *mut This) -> HResult {
    if out.is_null() {
        return com::FALSE;
    }
    match load_lut(&device) {
        Ok(program) => publish(device, Program::Compute(program), out),
        Err(error) => {
            eprintln!("oldwolf compute pipeline creation failed | {error:#}");
            com::FAIL
        }
    }
}

pub(super) unsafe extern "system" fn compute(
    this: This,
    desc: *const ComputeDescription,
    iid: *const Iid,
    out: *mut This,
) -> HResult {
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        if !out.is_null() {
            unsafe { out.write(ptr::null_mut()) };
        }
        return com::INVALID_ARGUMENT;
    };
    unsafe { create(this, desc, iid, out) }
}

pub(super) unsafe extern "system" fn compute_x(
    this: This,
    desc: *const ComputeDescription,
    count: u32,
    _: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HResult {
    if count != 0 {
        if !out.is_null() {
            unsafe { out.write(ptr::null_mut()) };
        }
        eprintln!("oldwolf compute extension records pending | count={count}");
        return com::NOT_IMPLEMENTED;
    }
    unsafe { compute(this, desc, iid, out) }
}

fn stream_record(data: &[u8]) -> Result<ComputeDescription> {
    let mut root = ptr::null_mut();
    let mut compute = None;
    let mut seen = BTreeSet::new();
    let mut graphics = false;
    let mut at = 0;
    while at < data.len() {
        let tag = u32::from_le_bytes(
            data.get(at..at + 4)
                .context("truncated pipeline stream tag")?
                .try_into()
                .unwrap(),
        );
        let length = match tag {
            0 => 16,
            1..=6 | 12 | 19 | 23 | 24 => 24,
            7 | 15 => 40,
            8 => 336,
            10 => 48,
            11 => 56,
            17 => 16,
            21 => 64,
            22 => 32,
            9 | 13 | 14 | 16 | 18 | 20 => 8,
            _ => bail!("unknown retail pipeline subobject {tag} at byte {at}"),
        };
        let record = data
            .get(at..at + length)
            .context("truncated pipeline subobject")?;
        ensure!(seen.insert(tag), "duplicate pipeline subobject {tag}");
        let read_u64 = |i| u64::from_le_bytes(record[i..i + 8].try_into().unwrap());
        let read_u32 = || u32::from_le_bytes(record[4..8].try_into().unwrap());
        match tag {
            0 => root = ptr::with_exposed_provenance_mut(read_u64(8) as usize),
            6 => {
                compute = Some(Code {
                    data: ptr::with_exposed_provenance(read_u64(8) as usize),
                    bytes: read_u64(16) as usize,
                })
            }
            18 => ensure!(read_u32() <= 1, "multiple pipeline device nodes"),
            19 => {} // The qualified Vulkan artifact provides its own native cache.
            20 => ensure!(read_u32() == 0, "nonzero pipeline flags"),
            _ => graphics = true,
        }
        at += length;
    }
    ensure!(
        !graphics,
        "retail graphics PSO stream has no native graphics recipe"
    );
    Ok(ComputeDescription {
        root,
        shader: compute.context("compute subobject absent")?,
    })
}

pub(super) unsafe extern "system" fn stream(
    this: This,
    desc: *const StreamDescription,
    iid: *const Iid,
    out: *mut This,
) -> HResult {
    if !out.is_null() {
        unsafe { out.write(ptr::null_mut()) };
    }
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return com::INVALID_ARGUMENT;
    };
    if desc.subobjects.is_null() || desc.bytes == 0 || desc.bytes > isize::MAX as usize {
        return com::INVALID_ARGUMENT;
    }
    let bytes = unsafe { std::slice::from_raw_parts(desc.subobjects, desc.bytes) };
    let mut native_miss = None;
    if super::bindless::enabled() {
        let mut root_handle = 0;
        match graphics::native::parse_with_root(bytes, &mut root_handle) {
            Ok(Some(gdesc)) => {
                if let Err(hr) = unsafe { validate_creation::<Pipeline>(iid, out) } {
                    return hr;
                }
                let Some(device) = (unsafe { Ref::<Device>::borrow_raw(this) }) else {
                    return com::INVALID_ARGUMENT;
                };
                match graphics::native::late::find(&device, &gdesc) {
                    Ok(program) => {
                        return unsafe { publish_graphics(device, program, root_handle as This, out) };
                    }
                    Err(why) => {
                        crate::status::pipeline_miss("graphics stream", &why);
                        static MISSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                        let n = MISSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                        if n <= 32 || n.is_power_of_two() {
                            println!("oldwolf native graphics miss | n={n} | {why}");
                        }
                        native_miss = Some(format!("{} | {why}", graphics::native::names(&gdesc)));
                    }
                }
            }
            Ok(None) => {}
            Err(error) => {
                static BAD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                let n = BAD.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                if n <= 16 || n.is_power_of_two() {
                    println!("oldwolf native graphics stream rejected | n={n} | {error:#}");
                }
            }
        }
    }
    match stream_record(bytes) {
        Ok(recipe) => unsafe { create(this, &recipe, iid, out) },
        Err(error) if stubbing() => {
            if let Err(hr) = unsafe { validate_creation::<Pipeline>(iid, out) } {
                return hr;
            }
            let Some(device) = (unsafe { Ref::<Device>::borrow_raw(this) }) else {
                return com::INVALID_ARGUMENT;
            };
            static STUBS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = STUBS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n <= 4 || n.is_power_of_two() {
                println!("oldwolf stream stub | n={n} | {error:#}");
            }
            let why = native_miss.unwrap_or_else(|| format!("{error:#}"));
            publish(device, Program::Stub(why.into()), out)
        }
        Err(error) => {
            eprintln!("oldwolf pipeline stream pending | {error:#}");
            com::NOT_IMPLEMENTED
        }
    }
}

/// Device slot 55 (0x1b8), not seen by the legacy layer: `(device, object,
/// u32, description, iid, out)` from the title's display setup
/// (+0x247a5c2). Bring-up: a stub pipeline when one is asked for, else the
/// interface is logged.
pub(super) unsafe extern "system" fn slot55(
    this: This,
    object: This,
    value: u32,
    _desc: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HResult {
    if !out.is_null() {
        unsafe { out.write(ptr::null_mut()) };
    }
    let pipeline = unsafe { com::supports::<Pipeline>(iid) };
    static CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n <= 4 {
        let wanted = unsafe { iid.as_ref() }.map(|iid| format!("{iid:02x?}"));
        println!("oldwolf device slot 55 | n={n} object={object:?} value={value:#x} pipeline-iid={pipeline} iid={wanted:?}");
    }
    let Some(device) = (unsafe { Ref::<Device>::borrow_raw(this) }) else {
        return com::INVALID_ARGUMENT;
    };
    if !(stubbing() && native::stub_native() && pipeline) {
        return com::NOT_IMPLEMENTED;
    }
    if out.is_null() {
        return com::FALSE;
    }
    publish(device, Program::Stub("device slot 55".into()), out)
}

pub(super) unsafe extern "system" fn set(this: This, pipeline: This) {
    let list = unsafe { &*this.cast::<List>() };
    let mut state = list.state.lock().unwrap_or_else(|e| e.into_inner());
    if state.closed {
        state.error = Some(com::INVALID_ARGUMENT);
        return;
    }
    match unsafe { Pipeline::from_raw(pipeline, &list.device) } {
        Ok(pipeline) => {
            if let Some(p) = &pipeline {
                match &p.program {
                    Program::Native(compute)
                        if !crate::pipeline_cache::demand_compute_pso() && (!compute.ready() || compute.needs_upgrade()) =>
                    {
                        list.device.compute_compiler.prioritize(compute);
                    }
                    Program::NativeGraphics(graphics)
                        if !graphics.ready() && !crate::pipeline_cache::demand_graphics_pso() => {
                        list.device.compute_compiler.enqueue_graphics(graphics);
                    }
                    _ => {}
                }
            }
            state.pipeline = pipeline;
        }
        Err(error) => {
            eprintln!("oldwolf SetPipelineState failed | {error:#}");
            state.error = Some(com::INVALID_ARGUMENT);
        }
    }
}

struct Uniform {
    address: u64,
    buffer: Arc<Buffer>,
    offset: u64,
    size: u64,
}

impl Uniform {
    fn read(device: &Device, location: &Slot, bytes_required: u32) -> Result<Self> {
        let Slot::Constant { address, size } = location else {
            bail!("LUT constant slot is not a CBV");
        };
        ensure!(*size >= bytes_required, "LUT constant range too small");
        let size = u64::from(*size);
        let (buffer, offset) = device.buffer_at_for(*address, size, "uniform buffer")?;
        let limits = &device.gpu.properties.limits;
        ensure!(
            offset.is_multiple_of(limits.min_uniform_buffer_offset_alignment.max(1))
                && size <= u64::from(limits.max_uniform_buffer_range),
            "invalid Vulkan uniform range"
        );
        Ok(Self {
            address: *address,
            buffer,
            offset,
            size,
        })
    }

    fn span(&self) -> Result<BufferSpan> {
        BufferSpan::new(&self.buffer, self.offset, self.size)
    }

    fn descriptor(&self) -> vk::DescriptorBufferInfo {
        vk::DescriptorBufferInfo::default()
            .buffer(self.buffer.handle)
            .offset(self.offset)
            .range(self.size)
    }

    fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.buffer, &other.buffer)
            && self.offset == other.offset
            && self.size == other.size
    }
}

pub(super) struct BoundDispatch {
    descriptors: lut::Descriptors,
    sampled: Arc<View>,
    storage: Arc<View>,
    constants: [Uniform; 2],
}

#[derive(Clone)]
struct DescriptorTable {
    base: u64,
    static_slots: [Option<Slot>; 4],
}

impl DescriptorTable {
    fn capture(device: &Device, base: u64, volatile: [bool; 4]) -> Result<Self> {
        let mut static_slots = [None, None, None, None];
        for (index, &late) in volatile.iter().enumerate() {
            if !late {
                static_slots[index] = Some(Self::slot(device, base, index)?);
            }
        }
        Ok(Self { base, static_slots })
    }

    fn slot(device: &Device, base: u64, index: usize) -> Result<Slot> {
        let offset = (index * 32) as u64;
        base.checked_add(offset)
            .and_then(|address| super::descriptors::slot_at(device, address))
            .with_context(|| format!("missing authored LUT descriptor at table byte {offset}"))
    }

    fn resolve(&self, device: &Device) -> Result<[Slot; 4]> {
        if let [Some(a), Some(b), Some(c), Some(d)] = &self.static_slots {
            return Ok([a.clone(), b.clone(), c.clone(), d.clone()]);
        }
        let mut slots = self.static_slots.clone();
        for (index, slot) in slots.iter_mut().enumerate() {
            if slot.is_none() {
                *slot = Some(Self::slot(device, self.base, index)?);
            }
        }
        Ok(slots.map(|slot| slot.expect("all missing slots were resolved")))
    }
}

fn bind(pipeline: &Pipeline, table: &DescriptorTable) -> Result<Arc<BoundDispatch>> {
    let device = &pipeline.device;
    let [sampled, storage, a, b] = table.resolve(device)?;
    let (Slot::Image(sampled), Slot::Image(storage)) = (sampled, storage) else {
        bail!("LUT sampled and storage slots require image views");
    };
    ensure!(
        !sampled.writable && storage.writable,
        "LUT image access mismatch"
    );
    let (tex, sampled_handle, _) = sampled
        .materialize_view()
        .context("LUT source image missing")?;
    let (target, storage_handle, _) = storage
        .materialize_view()
        .context("LUT target image missing")?;
    ensure!(
        tex.kind == vk::ImageType::TYPE_2D
            && tex.format == vk::Format::R32G32B32A32_SFLOAT
            && target.kind == vk::ImageType::TYPE_3D
            && target.format == vk::Format::R16G16B16A16_SFLOAT,
        "LUT image format or dimensionality mismatch"
    );
    let constants = [
        Uniform::read(device, &a, 128)?,
        Uniform::read(device, &b, 2704)?,
    ];
    let mut last = pipeline.bindings.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(existing) = &*last
        && Arc::ptr_eq(&sampled, &existing.sampled)
        && Arc::ptr_eq(&storage, &existing.storage)
        && constants
            .iter()
            .zip(&existing.constants)
            .all(|(a, b)| a.same(b))
    {
        return Ok(existing.clone());
    }
    let program = pipeline.compute()?;
    let selector = vk::DescriptorBufferInfo::default()
        .buffer(program.selector.handle)
        .range(program.selector.size);
    let descriptors = lut::Descriptors::new(
        &device.gpu,
        &program.native.sets,
        selector,
        [constants[0].descriptor(), constants[1].descriptor()],
        sampled_handle,
        storage_handle,
    )?;
    let bindings = Arc::new(BoundDispatch {
        descriptors,
        sampled,
        storage,
        constants,
    });
    *last = Some(bindings.clone());
    Ok(bindings)
}

enum DispatchBindings {
    Static(Arc<BoundDispatch>),
    Volatile {
        pipeline: Ref<Pipeline>,
        _heap: Ref<super::ViewHeap>,
        table: DescriptorTable,
    },
}

pub(super) struct Dispatch {
    program: Arc<LutProgram>,
    bindings: DispatchBindings,
    groups: [u32; 3],
}

impl BoundDispatch {
    pub(super) fn written(&self) -> Arc<super::Image> {
        self.storage
            .resident_image()
            .expect("qualified storage view")
    }
}

pub(super) struct RecordedDispatch {
    bindings: Arc<BoundDispatch>,
    upload: Option<super::placed::Upload>,
}

impl RecordedDispatch {
    pub(super) fn publish_layout_state(&self) {
        if self.upload.is_some()
            && let Some(img) = self.bindings.sampled.resident_image()
        {
            img.initialize();
        }
        self.bindings.written().initialize();
        self.bindings.storage.resource.mark_guest_gpu_written();
        if let Some(texture) = &self.bindings.storage.placed {
            texture.written();
        }
    }

    pub(super) fn collect_initialized_images(&self, out: &mut Vec<vk::Image>) {
        if self.upload.is_some()
            && let Some(img) = self.bindings.sampled.resident_image()
        {
            out.push(img.image);
        }
        out.push(self.bindings.written().image);
    }

    pub(super) fn complete(&self) {
        if let Some(upload) = &self.upload {
            self.bindings
                .sampled
                .placed
                .as_ref()
                .expect("placed upload")
                .complete(upload);
            self.bindings
                .sampled
                .resident_image()
                .expect("sampled image")
                .initialize();
        }
        self.bindings.written().initialize();
        self.bindings.storage.resource.mark_guest_gpu_written();
        if let Some(texture) = &self.bindings.storage.placed {
            texture.written();
        }
    }
}

impl Dispatch {
    pub(super) fn validate_bindings(&self, device: &Device) -> bool {
        use super::binding_validate as validation;
        let shader = "menu LUT";
        match &self.bindings {
            DispatchBindings::Static(bindings) => {
                let mut valid = validation::check_image(&bindings.storage.resource, vk::ImageUsageFlags::STORAGE, shader, "uav");
                if validation::validate_bindings() {
                    for (slot, cbv) in bindings.constants.iter().enumerate() {
                        let status = validation::classify_gpu_address(device, cbv.address, cbv.size);
                        if !status.is_readable_gpu_address() || cbv.buffer.is_dead() {
                            validation::log_mismatch("legacy_cbv", "invalid_cbv", shader,
                                &format!("cbv[{slot}]"), "live constant buffer",
                                &format!("address={:#x}+{:#x} {status:?}", cbv.address, cbv.size), "skip-command");
                            valid = false;
                        }
                    }
                }
                valid
            }
            DispatchBindings::Volatile { table, .. } => {
                use super::root::Class;
                let views = device.views.lock().unwrap_or_else(|e| e.into_inner());
                let mut pass = validation::ValidationPass::default();
                let mut valid = true;
                for (index, class) in [Class::Srv, Class::Uav, Class::Cbv, Class::Cbv].into_iter().enumerate() {
                    if table.static_slots[index].is_none() {
                        valid &= views.check_slot(device, table.base + index as u64 * 32, shader,
                            || format!("root[1][{index}]"), Some(class), false, &mut pass);
                    }
                }
                valid
            }
        }
    }

    pub(super) unsafe fn record(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        recording: &mut Recording<'_>,
        initialized: &mut BTreeSet<vk::Image>,
    ) -> Result<RecordedDispatch> {
        use vk::{AccessFlags2 as Access, PipelineStageFlags2 as Stage};
        let bindings = match &self.bindings {
            DispatchBindings::Static(bindings) => bindings.clone(),
            DispatchBindings::Volatile {
                pipeline, table, ..
            } => bind(pipeline, table)?,
        };
        let (sampled, _, _) = bindings
            .sampled
            .materialize_view()
            .context("qualified sampled view")?;
        let already_recorded = initialized.contains(&sampled.image);
        let seen = already_recorded || sampled.is_in_general();
        let upload = if super::core2::recording() {
            if let Some(texture) = &bindings.sampled.placed
                && !already_recorded
            {
                super::core2::defer_refresh(texture, Some(&bindings.sampled));
            }
            None
        } else if let Some(texture) = &bindings.sampled.placed
            && !already_recorded
            && !bindings.sampled.resource.is_guest_gpu_written()
            && texture.needs_upload()
        {
            match unsafe {
                texture.upload(
                    &bindings.sampled.resource.device,
                    &sampled,
                    cmd,
                    recording,
                    seen,
                )
            } {
                Ok(upload) => {
                    initialized.insert(sampled.image);
                    Some(upload)
                }
                Err(error) if seen => {
                    texture.defer_until_published();
                    super::bindless::note(
                        "LUT placed texture upload skipped",
                        format_args!("{} | {error:#}", texture.state()),
                    );
                    None
                }
                Err(error) => return Err(error),
            }
        } else {
            ensure!(seen, "LUT input has no contents");
            None
        };
        let written = bindings.written();
        let previous = !initialized.insert(written.image) || written.is_in_general();
        let barriers = [
            sampled.barrier(Stage::COMPUTE_SHADER, Access::SHADER_SAMPLED_READ, true),
            written.barrier(
                Stage::COMPUTE_SHADER,
                Access::SHADER_STORAGE_WRITE,
                previous,
            ),
        ];
        let [a, b] = &bindings.constants;
        let native = &self.program.native;
        recording.invalidate_compute_state();
        unsafe {
            recording.compute_uniforms(&[a.span()?, b.span()?]);
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&barriers),
            );
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, native.pipeline);
            bindings.descriptors.bind(device, cmd, native.layout);
            let [x, y, z] = super::indirect_guard::clamp_direct_dispatch(
                &native.gpu,
                self.groups,
                "lut",
            );
            if x > 0 && y > 0 && z > 0 {
                device.cmd_dispatch(cmd, x, y, z);
            }
        }
        Ok(RecordedDispatch { bindings, upload })
    }
}

/// Whether the card can start this many groups at once.
fn within_limits(groups: [u32; 3], limits: [u32; 3]) -> bool {
    groups.iter().zip(limits).all(|(&asked, most)| asked <= most)
}

/// What has to come before a program whose rays are real: a tree in every scene.
/// `Err` is for the program not to run at all.
fn before_rays(list: &List, program: &super::bindless::NativeCompute) -> std::result::Result<Option<Command>, ()> {
    if !program.has_real_rays() {
        return Ok(None);
    }
    super::own_memory::empty_scenes(&list.device.gpu).map_err(|error| {
        super::bindless::note("no tree for the rays", format_args!("{} {error:#}", program.name));
    })
}

pub(super) unsafe extern "system" fn dispatch(this: This, x: u32, y: u32, z: u32) {
    let list = unsafe { &*this.cast::<List>() };
    let mut state = list.state.lock().unwrap_or_else(|e| e.into_inner());
    let mut trees = None;
    let result = (|| -> Result<Option<(Command, u64)>> {
        ensure!(
            !state.closed && matches!(list.kind, 0 | 2),
            "dispatch requires an open compute or direct list"
        );
        let groups = [x, y, z];
        if groups.contains(&0) {
            return Ok(None);
        }
        let pipeline = state
            .pipeline
            .as_ref()
            .context("no compute pipeline bound")?;
        let limits = list.device.gpu.properties.limits.max_compute_work_group_count;
        if !within_limits(groups, limits) {
            // Only this one is left out. As an error of the list it took the
            // signals of the whole list with it, and the title waited for them
            // for good (run 1754).
            let program = match &pipeline.program {
                Program::Native(program) => &program.name[..],
                _ => "lut",
            };
            crate::status::skip(&crate::status::SKIPPED_DISPATCHES, "compute_group_limits");
            super::checkpoints::note_skip_or_miss("cs_group_limits", program, &format!("{x}x{y}x{z}"));
            eprintln!("oldwolf dispatch left out | groups={x}x{y}x{z} program={program}");
            return Ok(None);
        }
        if pipeline.is_stub() {
            STUB_DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            crate::status::skip(&crate::status::SKIPPED_DISPATCHES, "compute_stub");
            // Once per program: which compute work the title asks for that
            // is not native yet.
            let why = pipeline.stub_reason().map_or("stub", |w| &**w);
            super::checkpoints::note_skip_or_miss("cs_stub", &format!("{x}x{y}x{z}"), why);
            static SEEN: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
            let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
            if seen.len() < 512 && !seen.iter().any(|s| s == why) {
                seen.push(why.to_owned());
                println!("oldwolf stub dispatch first | groups={x}x{y}x{z} | {why}");
            }
            return Ok(None);
        }
        if let Program::Native(program) = &pipeline.program {
            if program.ambient_role.is_none()
                && program.skip.should_skip(crate::copy_backing::frame_number())
            {
                if let Some((native, count)) = grey_instead(list, &state, program, DispatchArgs::Direct(groups)) {
                    return Ok(Some((Command::native_dispatch(native), count)));
                }
                super::checkpoints::note_skip_or_miss("cs_skip", &program.name, "skip_list");
                super::skip::note_skipped(true, &program.name);
                return Ok(None);
            }
            if !program.ready() || program.needs_upgrade() {
                list.device.compute_compiler.prioritize(program);
            }
            match before_rays(list, program) {
                Ok(first) => trees = first,
                Err(()) => return Ok(None),
            }
            let (native, count) = NativeDispatch::new(&list.device, &state, state.holds.of(program), DispatchArgs::Direct(groups))?;
            return Ok(Some((Command::native_dispatch(native), count)));
        }
        let (base, volatile) = state.roots[0]
            .lut_table()
            .context("menu LUT requires the four descriptors in compute root-table slot 1")?;
        let table = DescriptorTable::capture(&list.device, base, volatile)?;
        let bindings = if volatile.contains(&true) {
            let heap = state.bound_heaps[0]
                .clone()
                .context("volatile LUT table lacks a view heap")?;
            DispatchBindings::Volatile {
                pipeline: pipeline.clone(),
                _heap: heap,
                table,
            }
        } else {
            DispatchBindings::Static(bind(pipeline, &table)?)
        };
        Ok(Some((Command::Dispatch(Dispatch {
            program: pipeline.compute()?.clone(),
            bindings,
            groups,
        }), 0)))
    })();
    state.commands.extend(trees);
    match result {
        Ok(Some((command, count))) => {
            state.native_dispatches += count;
            state.commands.push(command);
        }
        Ok(None) => {}
        Err(error) if error.is::<super::bindless::MissingConstant>() => {
            crate::status::skip(&crate::status::SKIPPED_DISPATCHES, "compute_missing_constant");
            super::checkpoints::note_skip_or_miss("cs_missing_const", "dispatch", &format!("{error:#}"));
            super::bindless::note(
                "dispatch requires a root constant",
                format_args!("{error:#}"),
            );
        }
        Err(error) => {
            eprintln!("oldwolf Dispatch failed | {error:#}");
            state.error = Some(com::NOT_IMPLEMENTED);
        }
    }
}

pub(super) fn dispatch_indirect(list: &List, batch: super::indirect::Batch) -> Result<bool> {
    let mut state = list.state.lock().unwrap_or_else(|e| e.into_inner());
    if state.closed || !matches!(list.kind, 0 | 2) {
        return Ok(false);
    }
    let Some(Program::Native(program)) = state.pipeline.as_ref().map(|pipeline| &pipeline.program) else {
        return Ok(false);
    };
    if program.ambient_role.is_none()
        && program.skip.should_skip(crate::copy_backing::frame_number())
    {
        if super::own_memory::grey_for(&program.name).is_some()
            && let Some((native, count)) = grey_instead(list, &state, program, DispatchArgs::Indirect(batch))
        {
            state.native_dispatches += count;
            state.commands.push(Command::native_dispatch(native));
            return Ok(true);
        }
        super::checkpoints::note_skip_or_miss("cs_skip", &program.name, "skip_list_indirect");
        super::skip::note_skipped(true, &program.name);
        return Ok(true);
    }
    if !program.ready() || program.needs_upgrade() {
        list.device.compute_compiler.prioritize(program);
    }
    let Ok(trees) = before_rays(list, program) else { return Ok(true) };
    let (native, count) = NativeDispatch::new(&list.device, &state, state.holds.of(program), DispatchArgs::Indirect(batch))?;
    state.commands.extend(trees);
    state.native_dispatches += count;
    state.commands.push(Command::native_dispatch(native));
    Ok(true)
}

/// The same dispatch with the grey resolve in place of `program`, which is left
/// out, if it is one of those ([`super::own_memory::grey_for`]).
fn grey_instead(
    list: &List,
    state: &super::ListState,
    program: &super::bindless::NativeCompute,
    args: DispatchArgs,
) -> Option<(NativeDispatch, u64)> {
    let grey = super::own_memory::grey_for(&program.name)?;
    match NativeDispatch::new(&list.device, state, state.holds.take_in(grey), args) {
        Ok(native) => Some(native),
        Err(error) => {
            super::bindless::note("no grey resolve", format_args!("{} {error:#}", program.name));
            None
        }
    }
}

static NATIVE_DISPATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(super) fn flush_native_dispatches(count: u64) {
    if count != 0 {
        NATIVE_DISPATCHES.fetch_add(count, std::sync::atomic::Ordering::Relaxed);
    }
}

enum DispatchArgs {
    Direct([u32; 3]),
    Indirect(super::indirect::Batch),
}

/// A dispatch of a [`Program::Native`]: its push constants resolved from
/// the root bindings when recorded, the images its static table reads name.
pub(super) struct NativeDispatch {
    program: Held<Arc<super::bindless::NativeCompute>>,
    set: vk::DescriptorSet,
    layout: vk::PipelineLayout,
    push: smallvec::SmallVec<[u32; 32]>,
    bounded_writes: bool,
    _root_buffers: super::bindless::RootBuffers,
    args: DispatchArgs,
    /// Handles of the static table reads: their contents are what the
    /// title wrote by submission (volatile tables), resolved then.
    reads: smallvec::SmallVec<[u64; 16]>,
    table_bindings: Vec<super::binding_validate::TableBinding>,
    table_spans: Vec<super::binding_validate::TableSpan>,
    dynamic_sync: Reach,
    copy_writes: Reach,
    core_guest_ranges: Vec<std::ops::Range<u64>>,
    ambient: Option<super::ambient::BindingHandles>,
    probe_rays: Option<super::probe_rays::Handles>,
    missed_reflections: Option<super::missed_reflections::Handles>,
    octa_diag: Option<Box<super::octa_diag::CullCapture>>,
    device: Held<Ref<Device>>,
}

pub(super) struct RecordedNative {
    images: super::bindless::Images,
    _indirect: Option<super::indirect::Inputs>,
    _guard_staging: Option<Arc<crate::memory::Buffer>>,
    _mesh: Vec<super::mesh::Keep>,
    ray_diag: Option<Box<super::ray_diag::Capture>>,
}

impl RecordedNative {
    pub(super) fn is_noop(&self) -> bool {
        self.images.is_noop()
            && self._indirect.is_none()
            && self._guard_staging.is_none()
            && self._mesh.is_empty()
            && self.ray_diag.is_none()
    }

    pub(super) fn note_producers(&self, produced: &mut BTreeSet<vk::Image>) {
        self.images.note_producers(produced);
    }

    pub(super) fn note_storage_writers(&self, note: impl FnMut(vk::Image)) {
        self.images.note_storage_writers(note);
    }

    pub(super) fn note_storage_images(&self, note: impl FnMut(&Arc<crate::image::Image>)) {
        self.images.note_storage_images(note);
    }

    pub(super) fn note_read_images(&self, note: impl FnMut(&Arc<crate::image::Image>)) {
        self.images.note_read_images(note);
    }

    pub(super) fn from_pass(images: super::bindless::Images, mesh: Vec<super::mesh::Keep>) -> Self {
        Self { images, _indirect: None, _guard_staging: None, _mesh: mesh, ray_diag: None }
    }

    pub(super) fn publish_layout_state(&self) {
        self.images.publish_layout_state();
    }

    pub(super) fn collect_initialized_images(&self, out: &mut Vec<vk::Image>) {
        self.images.collect_initialized_images(out);
    }

    pub(super) fn complete(&self) {
        self.images.complete();
        if let Some(capture) = &self.ray_diag {
            capture.log();
        }
        for keep in &self._mesh {
            keep.complete();
        }
    }

    /// [`Self::complete`] without the image states, which core 2 publishes
    /// once, when the batch is submitted.
    pub(super) fn finish(&self, gpu_done: bool) {
        self.images.finish();
        if gpu_done && let Some(capture) = &self.ray_diag {
            capture.log();
        }
        for keep in &self._mesh {
            keep.finish(gpu_done);
        }
    }
}

impl NativeDispatch {
    pub(super) fn uses_in_place(&self) -> bool {
        self._root_buffers.uses_in_place()
    }

    pub(super) fn may_write_shader_memory(&self) -> bool {
        !self.program.uses_untranslated_raw_title_memory()
            && self.program.buffer_effects().may_write_any()
    }

    pub(super) fn small_direct_dispatch(&self) -> bool {
        self._root_buffers.uses_private_in_place() && matches!(self.args, DispatchArgs::Direct(groups)
            if groups.into_iter().fold(1u32, u32::saturating_mul) <= 1024)
    }

    pub(super) fn track_copy_roots(&self, batch: &mut crate::copy_backing::Batch) {
        if self.program.uses_untranslated_raw_title_memory() {
            return;
        }
        let may_write = self.program.buffer_effects().raw;
        self._root_buffers.track_copy_roots(batch, may_write, self.program.root_writes());
        if self.program.title_memory() {
            crate::title_memory::track(batch, may_write);
        }
    }

    pub(super) fn indirect_batch(&self) -> Option<&super::indirect::Batch> {
        match &self.args {
            DispatchArgs::Indirect(batch) => Some(batch),
            DispatchArgs::Direct(_) => None,
        }
    }

    /// It writes the light of particles, which our stand-in holds back.
    pub(super) fn lights_particles(&self) -> bool {
        self.ambient.is_some_and(|ambient| ambient.role == super::ambient::Role::Sparks)
    }

    pub(super) fn single_indirect_batch(&self) -> Option<&super::indirect::Batch> {
        match &self.args {
            DispatchArgs::Indirect(batch) if batch.max == 1 && batch.count.is_none() => Some(batch),
            _ => None,
        }
    }

    /// `packed`: also one that runs in its packed form, whose size is halved in
    /// the batch ([`pack64_now`](Self::pack64_now)).
    pub(super) fn can_batch_indirect_guard(&self, profile: Option<&super::world_profile::BatchRecorder>, packed: bool) -> bool {
        !self.program.uses_untranslated_raw_title_memory()
            && (packed || !self.use_pack64())
            && self.ambient.is_none()
            && self.probe_rays.is_none()
            && self.missed_reflections.is_none()
            && cs_fill_after(&self.program.name).is_none()
            && !profile.is_some_and(|p| p.splits(&self.program.name))
    }

    pub(super) fn writable_root_ranges(&self, out: &mut Vec<(u64, u64)>) {
        out.extend(self._root_buffers.writable().filter_map(|(addr, bytes)| {
            (addr != 0 && bytes != 0).then(|| (addr, addr.saturating_add(bytes)))
        }));
    }

    pub(super) fn visit_guest_ranges(&self, mut visit: impl FnMut(std::ops::Range<u64>)) {
        self._root_buffers.visit_guest_ranges(&mut visit);
        for range in &self.core_guest_ranges {
            visit(range.clone());
        }
    }

    pub(super) fn writable_roots_live(&self) -> bool {
        self.program.uses_untranslated_raw_title_memory() || self._root_buffers.writable_roots_live()
    }

    pub(super) fn checkpoint_label(&self) -> String {
        let launch = match &self.args {
            DispatchArgs::Direct([x, y, z]) => format!("{x}x{y}x{z}"),
            DispatchArgs::Indirect(batch) => format!("indirect at {:#x} max={}", batch.offset, batch.max),
        };
        format!("compute shader={} words={} groups={launch}", self.program.name, self.program.word_count())
    }

    /// For `guest::page_story`.
    pub(super) fn story(&self, out: &mut Vec<crate::guest::page_story::Written>) {
        let name = &self.program.name;
        let shader = name.get(..16).and_then(|hash| u64::from_str_radix(hash, 16).ok()).unwrap_or(0);
        let groups = if let DispatchArgs::Direct(groups) = &self.args { *groups } else { [0; 3] };
        let recorded = crate::guest::page_story::now();
        out.extend(self._root_buffers.writable().map(|(address, bytes)| {
            crate::guest::page_story::Written { address, bytes, shader, groups, recorded }
        }));
    }

    pub(super) fn effects(&self) -> super::core2::uses::Effects {
        let effects = self.program.buffer_effects();
        super::core2::uses::Effects {
            buffers: effects.may_write(),
            images: effects.image,
            heap: self.program.push.iter().any(|word| word.root == victory_shader::native::RootType::ResourceHeap),
            raw: self.program.title_memory() || self.program.uses_untranslated_raw_title_memory(),
        }
    }

    /// Its roots and its arguments, for `FRAME_USES`.
    pub(super) fn visit_uses(&self, mut visit: impl FnMut(std::ops::Range<u64>, bool)) {
        self._root_buffers.visit_uses(self.program.buffer_effects().raw, &mut visit);
        let Some(batch) = self.indirect_batch() else { return };
        if let Some(address) = batch.arguments.guest_address() {
            let start = address + batch.offset;
            visit(start..start + batch.bytes(), false);
        }
        if let Some((count, offset)) = &batch.count
            && let Some(address) = count.guest_address()
        {
            visit(address + offset..address + offset + 4, false);
        }
    }

    pub(super) fn trace_direct_writes(&self, command: usize) {
        self._root_buffers.trace_direct_writes(&self.program.name, command);
    }

    pub(super) fn shader_name(&self) -> &str {
        &self.program.name
    }

    fn direct_groups(&self) -> Option<[u32; 3]> {
        match &self.args {
            DispatchArgs::Direct(groups) => Some(*groups),
            DispatchArgs::Indirect(_) => None,
        }
    }

    pub(super) fn program_key(&self) -> usize {
        Arc::as_ptr(&self.program).addr()
    }

    fn new(
        device: &Ref<Device>,
        state: &super::ListState,
        program: Held<Arc<super::bindless::NativeCompute>>,
        args: DispatchArgs,
    ) -> Result<(Self, u64)> {
        let buffer_effects = program.buffer_effects();
        let _mappings = crate::guest::root_host::enabled().then(super::held::title_memory_reading);
        if program.title_memory() {
            crate::title_memory::prepare();
        }
        let mut push: smallvec::SmallVec<[u32; 32]> = smallvec::smallvec![0u32; program.push_dwords as usize];
        let mut root_buffers = super::bindless::RootBuffers::default();
        if program.uses_untranslated_raw_title_memory() {
            let (set, layout) = Look::new(device).native().context("native set unavailable")?;
            return Ok((Self {
                program,
                set,
                layout,
                push,
                bounded_writes: false,
                _root_buffers: root_buffers,
                args,
                reads: smallvec::SmallVec::new(),
                table_bindings: Vec::new(),
                table_spans: Vec::new(),
                dynamic_sync: Reach::default(),
                copy_writes: Reach::default(),
                core_guest_ranges: Vec::new(),
                ambient: None,
                probe_rays: None,
                missed_reflections: None,
                octa_diag: None,
                device: state.holds.of(device),
            }, 0));
        }
        root_buffers.retain_heaps(&state.bound_heaps, &state.holds);
        thread_local! {
            static RANGES: std::cell::Cell<Vec<(u32, usize, u64)>> = const { std::cell::Cell::new(Vec::new()) };
        }
        let mut ranges = RANGES.take();
        ranges.clear();
        let heaps = state
            .bound_heaps
            .each_ref()
            .map(|h| h.as_ref().map_or(0, |h| h.start));
        if buffer_effects.raw {
            root_buffers.admit_in_place_roots(device, &state.roots[0], &program.name, &program.push)?;
        }
        // Only reads the tables: shared with the other record threads.
        let views = Look::new(device);
        let (set, layout) = views.native().context("native set unavailable")?;
        let resolved = super::bindless::resolve_push(
            device,
            &views,
            &state.roots[0],
            heaps,
            &program.name,
            &program.push,
            0,
            &mut push,
            &mut ranges,
            &mut root_buffers,
            &state.holds,
            buffer_effects.raw,
        )
        .with_context(|| format!("compute shader {}", program.name));
        if let Err(err) = resolved {
            RANGES.set(ranges);
            return Err(err);
        }
        root_buffers.share_compute_roots(device, &program.push, &mut push);
        let mut bounded_writes = false;
        if root_buffers.uses_in_place() {
            for span in program.root_span_words() {
                let bytes = root_buffers.write_span(span.slot);
                push[span.len as usize] = bytes;
                bounded_writes |= bytes != u32::MAX;
            }
        }
        use super::binding_validate::{self as validation, TableBinding};
        let mut reads: smallvec::SmallVec<[u64; 16]> = smallvec::SmallVec::with_capacity(program.table_uses.len());
        let mut copy_writes = Reach::default();
        let validate = validation::validate_bindings() || validation::guard_gpu_writes();
        let root = &state.roots[0];
        let fast_prep = crate::live::on(crate::live::Id::FastDispatchPrep);
        let mut table_bindings = Vec::new();
        let mut table_spans = Vec::new();
        if fast_prep {
            let mut slot_map: [Option<(usize, u64)>; 32] = [None; 32];
            for &(idx, root_slot, base) in &ranges {
                let i = idx as usize;
                if i < slot_map.len() && slot_map[i].is_none() {
                    slot_map[i] = Some((root_slot, base));
                }
            }
            let copy_on = crate::copy_backing::enabled();
            for &(index, offset) in &program.table_uses {
                let found = if (index as usize) < slot_map.len() {
                    slot_map[index as usize]
                } else {
                    ranges.iter().find(|r| r.0 == index).map(|&(_, rs, b)| (rs, b))
                };
                if let Some((root_slot, base)) = found {
                    let at = base + u64::from(offset) * 32;
                    reads.push(at);
                    if copy_on && super::bindless::table_may_write(root, root_slot, offset) {
                        copy_writes.push(at);
                    }
                    if validate {
                        table_bindings.push(TableBinding {
                            base,
                            root_slot,
                            index: offset,
                            class: root.table_entry_class(root_slot, offset),
                        });
                    }
                }
            }
        } else {
            for &(index, offset) in &program.table_uses {
                if let Some(&(_, root_slot, base)) = ranges.iter().find(|r| r.0 == index) {
                    let at = base + u64::from(offset) * 32;
                    reads.push(at);
                    if crate::copy_backing::enabled() && super::bindless::table_may_write(root, root_slot, offset) {
                        copy_writes.push(at);
                    }
                    if validate {
                        table_bindings.push(TableBinding { base, root_slot, index: offset,
                            class: root.table_entry_class(root_slot, offset) });
                    }
                }
            }
        }
        let mut dynamic_sync = Reach::default();
        if validate {
            validation::add_table_spans(root, &ranges, program.dynamic_tables, &mut table_spans);
        }
        if program.dynamic_tables {
            super::bindless::dynamic_reads(root, &program.push, &mut dynamic_sync, &mut copy_writes);
            if !crate::image::lazy_textures_on() {
                reads.extend(std::mem::take(&mut dynamic_sync).iter());
            }
        }
        let ambient = program
            .ambient_role
            .and_then(|role| super::ambient::BindingHandles::capture(role, root));
        if let Some(handles) = &ambient {
            handles.add_reads(&mut reads);
        }
        let probe_rays = program.sky_rays.then(|| super::probe_rays::Handles::capture(root)).flatten();
        let missed_reflections =
            program.reflections.then(|| super::missed_reflections::Handles::capture(root)).flatten();
        if let Some(handles) = &probe_rays {
            handles.add_reads(&mut reads);
        }
        // Pieces that are in order each: a merge, and no sorting.
        if fast_prep {
            if reads.len() > 1 && reads.windows(2).any(|w| w[0] >= w[1]) {
                reads.sort_unstable();
                reads.dedup();
            }
        } else {
            reads.sort();
            reads.dedup();
        }
        let mut core_guest_ranges = Vec::new();
        // Only the core before core 2 asks for them.
        if crate::guest::core_memory::enabled()
            && let Look::Tables(views) = &views
        {
            for at in reads.iter().copied().chain(dynamic_sync.iter()) {
                match &views.shader_slot(at) {
                    Some(super::descriptors::Slot::Buffer(desc)) => {
                        if let Some(addr) = desc.guest_address() {
                            let len = desc.byte_len();
                            if len != 0 {
                                core_guest_ranges.push(addr..addr.saturating_add(len));
                            }
                        }
                    }
                    Some(
                        super::descriptors::Slot::Constant { address, size }
                        | super::descriptors::Slot::Plain { address, size, .. },
                    ) => {
                        if *address != 0 && *size != 0 {
                            core_guest_ranges.push(*address..address.saturating_add(u64::from(*size)));
                        }
                    }
                    _ => {}
                }
            }
        }
        dynamic_sync.settle();
        copy_writes.settle();
        let deferred_count = if NATIVE_DISPATCHES.load(std::sync::atomic::Ordering::Relaxed) < 16 {
            let n = NATIVE_DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n <= 16 {
                let groups = match &args {
                    DispatchArgs::Direct(groups) => format!("{groups:?}"),
                    DispatchArgs::Indirect(batch) => format!("indirect@{:#x} max={}", batch.offset, batch.max),
                };
                println!("oldwolf native dispatch | n={n} program={} groups={groups} reads={} push={push:x?}",
                    program.name, reads.len());
            }
            0
        } else {
            1
        };
        if crate::pipeline_cache::parallel_title_pipelines() {
            device.compute_compiler.require_workers()?;
            if bounded_writes {
                device.compute_compiler.request_bounded(&program)?;
            } else {
                device.compute_compiler.prioritize(&program);
            }
        }
        let octa_diag = if super::octa_diag::cull_active(&program.name) {
            let groups = match &args {
                DispatchArgs::Direct(g) => format!("{g:?}"),
                DispatchArgs::Indirect(b) => format!("indirect@{:#x} max={}", b.offset, b.max),
            };
            super::octa_diag::CullCapture::capture(&program.name, &ranges, &views, &push, groups)
        } else {
            None
        };
        RANGES.set(ranges);
        Ok((Self { program, set, layout, push, bounded_writes, _root_buffers: root_buffers,
            args, reads, table_bindings, table_spans, dynamic_sync, copy_writes, core_guest_ranges,
            ambient, probe_rays, missed_reflections, octa_diag, device: state.holds.of(device) }, deferred_count))
    }

    pub(super) fn validate_bindings(
        &self, views: &super::descriptors::Tables, pass: &mut super::binding_validate::ValidationPass,
    ) -> bool {
        use super::binding_validate as validation;
        let shader = self.shader_name();
        let mut valid = self._root_buffers.validate(&self.device, shader, pass);
        for binding in &self.table_bindings {
            valid &= binding.check(&self.device, views, shader, pass, false);
        }
        for span in &self.table_spans {
            span.check(&self.device, views, shader, pass, &self.table_bindings);
        }
        if let DispatchArgs::Indirect(batch) = &self.args {
            valid &= validation::check_buffer(&self.device, &batch.arguments, batch.offset, batch.bytes(), false,
                "indirect_args", shader, "argument buffer");
            if let Some((counter, offset)) = &batch.count {
                valid &= validation::check_buffer(&self.device, counter, *offset, 4, false,
                    "indirect_args", shader, "count buffer");
            }
        }
        valid
    }

    pub(super) fn static_sync_handles(&self) -> &[u64] {
        &self.reads
    }

    /// What it is made of but for what its descriptors name, for
    /// `CORE2_REUSE_COUNT`.
    pub(super) fn makeup(&self) -> super::core2::reuse::Makeup {
        use super::core2::reuse::{Makeup, Of};
        let mut makeup = Makeup::default();
        makeup.add(Of::Program, (Arc::as_ptr(&self.program).addr(), self.bounded_writes));
        match &self.args {
            DispatchArgs::Direct(groups) => makeup.add(Of::Program, groups),
            DispatchArgs::Indirect(batch) => batch.note(&mut makeup),
        }
        makeup.push(&self.program.push, 0, &self.push);
        makeup.tables(&self.reads, &self.dynamic_sync);
        makeup
    }

    pub(super) fn dynamic_sync_handles(&self) -> &Reach {
        &self.dynamic_sync
    }

    pub(super) fn copy_write_handles(&self) -> &Reach {
        let effects = self.program.buffer_effects();
        if !effects.may_write() || self.copy_writes.is_empty() {
            return &super::reach::NOTHING;
        }
        if !effects.typed && self.program.root_writes().is_some_and(|writes| {
            writes.covers_all_stores(effects.physical_stores, |slot| self._root_buffers.covers_store(slot))
        }) {
            return &super::reach::NOTHING;
        }
        &self.copy_writes
    }

    pub(super) fn use_pack64(&self) -> bool {
        if self.bounded_writes || !self.program.pack64_wanted() {
            return false;
        }
        match &self.args {
            DispatchArgs::Direct([gx, _, _]) => *gx >= 2 || self.program.pack64_explicit(),
            DispatchArgs::Indirect(super::indirect::Batch { max: 1, count: None, .. }) => {
                self.program.pack64_indirect_ok()
            }
            _ => false,
        }
    }

    /// Whether it would be recorded in its packed form now.
    pub(super) fn pack64_now(&self) -> bool {
        self.use_pack64() && matches!(self.program.pack64_ready(), Some(Ok(_)))
    }

    /// `allow_pack`: false when the indirect size was already checked in a
    /// batch as it is, not halved for the packed form.
    fn selected_pipeline_with_pack64(&self, allow_pack: bool) -> Result<(vk::Pipeline, bool)> {
        if self.bounded_writes {
            Ok((self.program.bounded_pipeline()?, false))
        } else if allow_pack && self.use_pack64() {
            match self.program.pack64_ready() {
                Some(Ok(pipeline)) => Ok((pipeline, true)),
                Some(Err(reason)) => {
                    static TOLD: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                    if TOLD.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
                        eprintln!("oldwolf cs pack64 fallback | shader={} reason={reason}", self.program.name);
                    }
                    Ok((self.program.pipeline()?, false))
                }
                None => Ok((self.program.pipeline()?, false)),
            }
        } else {
            Ok((self.program.pipeline()?, false))
        }
    }

    fn selected_pipeline(&self) -> Result<vk::Pipeline> {
        self.selected_pipeline_with_pack64(true).map(|(pipeline, _)| pipeline)
    }

    pub(super) fn pipeline_pending(&self) -> bool {
        crate::pipeline_cache::parallel_title_pipelines() && self.program.pipeline_work_pending(self.bounded_writes)
    }

    pub(super) fn wait_pipeline_ready(&self, shutdown: &std::sync::atomic::AtomicBool) {
        if self.pipeline_pending() {
            self.program.wait_pipeline_ready(self.bounded_writes, shutdown);
        }
    }

    pub(super) fn prepare_pipeline(&self) -> Result<()> {
        match self.selected_pipeline() {
            Ok(_) => Ok(()),
            Err(error) if crate::pipeline_journal::is_quarantined_error(&error) => Ok(()),
            Err(error) => Err(error),
        }
    }

    #[cfg(test)]
    pub(super) fn test_with_reads(
        device: Ref<Device>,
        program: Arc<super::bindless::NativeCompute>,
        set: vk::DescriptorSet,
        layout: vk::PipelineLayout,
        push: Vec<u32>,
        reads: Vec<u64>,
    ) -> Self {
        Self {
            program: Held::own(program),
            set,
            layout,
            push: push.into(),
            bounded_writes: false,
            _root_buffers: Default::default(),
            args: DispatchArgs::Direct([1, 1, 1]),
            copy_writes: {
                let mut writes = Reach::default();
                reads.iter().for_each(|&at| writes.push(at));
                writes
            },
            reads: reads.into(),
            table_bindings: Vec::new(),
            table_spans: Vec::new(),
            dynamic_sync: Reach::default(),
            core_guest_ranges: Vec::new(),
            ambient: None,
            probe_rays: None,
            missed_reflections: None,
            octa_diag: None,
            device: Held::own(device),
        }
    }

    #[cfg(test)]
    pub(super) fn test_indirect(mut self, arguments: Ref<super::Resource>, offset: u64) -> Self {
        self.args = DispatchArgs::Indirect(super::indirect::Batch {
            kind: crate::signature::IndirectKind::Dispatch, stride: 12, max: 1, arguments, offset, count: None,
        });
        self
    }

    pub(super) unsafe fn record(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        recording: &mut Recording<'_>,
        initialized: &mut BTreeSet<vk::Image>,
        frame: u64,
        batch_images: Option<&super::descriptors::BatchImages>,
        batch_shared: Option<&super::bindless::Shared>,
        profile: Option<&mut super::world_profile::BatchRecorder>,
    ) -> Result<RecordedNative> {
        unsafe {
            self.record_with_preguarded(
                device, cmd, recording, initialized, frame, batch_images, batch_shared, profile, None,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn record_with_preguarded(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        recording: &mut Recording<'_>,
        initialized: &mut BTreeSet<vk::Image>,
        frame: u64,
        batch_images: Option<&super::descriptors::BatchImages>,
        batch_shared: Option<&super::bindless::Shared>,
        mut profile: Option<&mut super::world_profile::BatchRecorder>,
        preguarded: Option<(super::indirect::Inputs, Arc<crate::memory::Buffer>, u64, bool)>,
    ) -> Result<RecordedNative> {
        use crate::copy_backing::timing::{Phase as Timed, measure};
        let _timed_dispatch = measure(Timed::RecordDispatch);
        if self.program.uses_untranslated_raw_title_memory() {
            static SKIP_RAW_LOG: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
            let mut seen = SKIP_RAW_LOG.lock().unwrap_or_else(|e| e.into_inner());
            if seen.len() < 128 && !seen.iter().any(|s| s == &self.program.name) {
                seen.push(self.program.name.clone());
                eprintln!(
                    "oldwolf core memory skipped raw-title-address compute | n={} program={} words={}",
                    seen.len(),
                    self.program.name,
                    self.program.word_count()
                );
            }
            return Ok(RecordedNative {
                images: super::bindless::Images::default(),
                _indirect: None,
                _guard_staging: None,
                _mesh: Vec::new(),
                ray_diag: None,
            });
        }
        // A compiled recipe can be required even while unknown recipes are stubbed.
        static REQUIRE_READY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let require_ready = *REQUIRE_READY
            .get_or_init(|| std::env::var_os("OLDWOLF_REQUIRE_COMPUTE").is_some_and(|v| v == "1"));
        if stubbing() && !require_ready && !wait_for_pending() && !self.program.ready()
            && !crate::image_memory::scratch_budget()
        {
            self.device.compute_compiler.prioritize(&self.program);
            crate::status::skip(&crate::status::SKIPPED_DISPATCHES, "compute_pending");
            super::checkpoints::note_skip_or_miss("cs_pending", &self.program.name, "compiling");
            static SKIP_LOG: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
            let mut seen = SKIP_LOG.lock().unwrap_or_else(|e| e.into_inner());
            if seen.len() < 128 && !seen.iter().any(|s| s == &self.program.name) {
                seen.push(self.program.name.clone());
                println!(
                    "oldwolf native dispatch skipped while compiling | program={} words={}",
                    self.program.name,
                    self.program.word_count()
                );
            }
            return Ok(RecordedNative {
                images: super::bindless::Images::default(),
                _indirect: None,
                _guard_staging: None,
                _mesh: Vec::new(),
                ray_diag: None,
            });
        }
        let halved = preguarded.as_ref().map(|p| p.3);
        let (pipeline, pack64_active) = match self.selected_pipeline_with_pack64(halved != Some(false)) {
            Ok(pair) => pair,
            Err(error) if crate::pipeline_journal::is_quarantined_error(&error) => {
                crate::status::skip(&crate::status::SKIPPED_DISPATCHES, "compute_quarantined");
                super::checkpoints::note_skip_or_miss("cs_quarantined", &self.program.name, "quarantined");
                return Ok(RecordedNative::from_pass(super::bindless::Images::default(), Vec::new()));
            }
            Err(error) => return Err(error),
        };
        let mut preguarded_staging = None;
        // Halved for a form that is not there any more: its own check then.
        let preguarded = preguarded.filter(|p| !p.3 || pack64_active);
        let indirect = match (&self.args, preguarded) {
            (DispatchArgs::Indirect(_), Some((inputs, staging, offset, _))) => {
                preguarded_staging = Some((staging, offset));
                Some(inputs)
            }
            (DispatchArgs::Indirect(batch), None) => Some(batch.resolve()?),
            (DispatchArgs::Direct(_), _) => None,
        };
        let fast = fast_dispatch_record();
        let mut images = super::bindless::Images::default();
        let mut barriers = Vec::new();
        let (guard_staging, ray_diag) = unsafe {
            let timed_images = measure(Timed::RecordDispatchImages);
            images.prepare(
                &self.device,
                &self.reads,
                &[&self.dynamic_sync],
                frame,
                cmd,
                recording,
                initialized,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                &[],
                &mut barriers,
                batch_images,
                batch_shared,
            )?;
            drop(timed_images);
            if !barriers.is_empty() {
                device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&barriers));
            }
            images.trace_table_images(&self.program.name, frame);
            let extra_trace_imgs = images.trace_target_slots(
                &self.device,
                &self.program.name,
                frame,
                &self.push,
                &self.reads,
                &self.copy_writes,
            );
            images.copy_table_images(&self.device.gpu, device, cmd, &self.program.name, frame);
            if !extra_trace_imgs.is_empty() {
                super::table_image_trace::copy_tables(
                    &self.device.gpu,
                    device,
                    cmd,
                    &self.program.name,
                    frame,
                    &extra_trace_imgs,
                );
            }
            if super::shadow_bound::water_light_bound_enabled()
                && super::table_image_trace::matches_hash(&self.program.name, "6f225b641c5b0708")
            {
                super::shadow_bound::poll_water_triggers(frame);
            }
            if super::table_image_trace::desc_race_enabled() {
                let mut extra_slots = Vec::new();
                if super::table_image_trace::matches_hash(&self.program.name, "7b2c3c1db2298f44")
                    && let Some(&base) = self.push.get(5)
                {
                    extra_slots.push(base.wrapping_add(13));
                }
                if super::table_image_trace::matches_hash(&self.program.name, "6f225b641c5b0708")
                    && let Some(&base) = self.push.get(4)
                {
                    extra_slots.push(base.wrapping_add(6));
                    extra_slots.push(base.wrapping_add(22));
                }
                images.note_desc_race_use(
                    &self.device,
                    &self.program.name,
                    &self.reads,
                    &extra_slots,
                    batch_shared,
                );
            }
            let mut guard_staging = None;
            let guarded_indirect = if let Some((staging, offset)) = preguarded_staging {
                let handle = staging.handle;
                guard_staging = Some(staging);
                Some((handle, offset, 1, 16))
            } else if let (DispatchArgs::Indirect(batch), Some(inputs)) = (&self.args, &indirect) {
                let _timed_ind = measure(Timed::RecordIndirect);
                use super::indirect_guard as guard;
                // One size and no count: the card can read it itself.
                // Exception: CS_PACK64 needs the 1-thread GPU guard to halve X and save origX in staging+12,
                // even when TITLE_DISPATCH_ARGS=1 skips the guard for all other indirect dispatches.
                let plain = batch.max == 1 && batch.count.is_none();
                let guarded = (plain && pack64_active)
                    || (guard::enabled()
                        && !(plain && crate::live::on(crate::live::Id::TitleDispatchArgs)));
                if plain && guarded {
                    inputs.reads(recording, true)?;
                    let (staging, offset) = guard::record_indirect_dispatch(
                        &self.device, device, cmd, inputs, batch.offset, &self.program.name, pack64_active,
                    )?;
                    recording.invalidate_compute_state();
                    let handle = staging.handle;
                    guard_staging = Some(staging);
                    Some((handle, offset, 1, 16))
                } else if batch.count.is_some() || guarded {
                    inputs.reads(recording, true)?;
                    let (staging, offset) = guard::record_commands(&self.device, device, cmd, batch, inputs, [0; 2], &self.program.name, [true; 2])?;
                    recording.invalidate_compute_state();
                    guard::trace_staged_args(&self.device, device, cmd, &self.program.name,
                        &(staging.clone(), offset), batch.max, frame);
                    let handle = staging.handle;
                    guard_staging = Some(staging);
                    Some((handle, offset, batch.max, guard::COMMAND_STRIDE))
                } else {
                    inputs.reads(recording, false)?;
                    guard::emit_sync_barrier(device, cmd);
                    Some((inputs.arguments.backing.handle, inputs.arguments.offset, batch.max, batch.stride))
                }
            } else {
                None
            };
            let trace_depth = recording.depth_trace_batch.is_some() && images.has_depth_writes();
            if trace_depth && let Some(p) = profile.as_deref_mut() {
                p.mark_static(device, cmd, super::world_profile::OpKind::Other, "depth prepare", 1);
            }
            let mut split = profile.as_deref_mut().filter(|p| p.splits(&self.program.name));
            let mut moved = None;
            if split.is_some() && let Some(shared) = batch_shared {
                let gpu = &self.device.gpu;
                match super::pass_input::record(gpu, device, cmd, &self.program.name, &self.push, shared) {
                    Ok(copy) => moved = copy,
                    Err(e) => eprintln!("oldwolf pass input failed | {} {e:#}", self.program.name),
                }
                recording.invalidate_compute_state();
            }
            let octa_cull = self
                .octa_diag
                .as_deref()
                .and_then(|c| unsafe { c.record_pre(&self.device.gpu, device, cmd, frame, &|g| {
                    let views = self.device.views.lock().unwrap_or_else(|e| e.into_inner());
                    views.bindless.as_ref().and_then(|b| b.read_record_words(g))
                }) });
            let direct_clamped = match &self.args {
                DispatchArgs::Direct([x, y, z]) => Some(super::indirect_guard::clamp_direct_dispatch(
                    &self.device.gpu,
                    [*x, *y, *z],
                    &self.program.name,
                )),
                DispatchArgs::Indirect(_) => None,
            };
            let pack_push = if pack64_active {
                let mut words = self.push.clone();
                if words.len() < 32 {
                    words.resize(32, 0);
                }
                match (direct_clamped, &guard_staging, guarded_indirect) {
                    (Some([gx, _, _]), _, _) => {
                        words[super::pack64::PUSH_LO as usize] = gx;
                        words[super::pack64::PUSH_HI as usize] = 0;
                    }
                    (None, Some(staging), Some((_, offset, 1, 16))) => {
                        let orig_x_addr = staging.address + offset + 12;
                        words[super::pack64::PUSH_LO as usize] = orig_x_addr as u32;
                        words[super::pack64::PUSH_HI as usize] =
                            ((orig_x_addr >> 32) as u32) | super::pack64::INDIRECT_HI_TAG;
                    }
                    _ => {}
                }
                Some(words)
            } else {
                None
            };
            let push_words: &[u32] = pack_push.as_deref().unwrap_or(&self.push);
            let ray_diag = super::ray_diag::begin(
                &self.device, device, cmd, frame, &self.program, self.layout, push_words,
                !pack64_active && split.is_none() && !self.bounded_writes,
            );
            let pipeline = ray_diag.as_ref().and_then(|capture| capture.pipeline()).unwrap_or(pipeline);
            let binds = if fast || recording.compute_bind_reuse {
                recording.bind_compute_state(device, cmd, pipeline, self.layout, self.set, push_words)
            } else {
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
                crate::buffer_views::bind(device, cmd, vk::PipelineBindPoint::COMPUTE, self.layout, self.set);
                if !push_words.is_empty() {
                    let bytes = std::slice::from_raw_parts(push_words.as_ptr().cast::<u8>(), push_words.len() * 4);
                    device.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::ALL, 0, bytes);
                }
                (true, true, push_words.len())
            };
            self._root_buffers.trace_core(&self.program.name, || self.checkpoint_label(), &self.push);
            // GPU progress marker: a hang after the last finished draw is named
            // by the dispatch that started and never finished.
            let _marker = if super::draw_markers::fast_draw_markers() {
                let entry = match &self.args {
                    DispatchArgs::Direct(g) => super::draw_markers::FastEntry::DispatchDirect { groups: *g },
                    DispatchArgs::Indirect(batch) => super::draw_markers::FastEntry::DispatchIndirect {
                        max: batch.max,
                        has_count: batch.count.is_some(),
                        guarded: guard_staging.is_some(),
                    },
                };
                super::draw_markers::begin_fast(&self.device.gpu, cmd, &self.program.name, entry)
            } else {
                super::draw_markers::begin(&self.device.gpu, cmd, || match &self.args {
                    DispatchArgs::Direct(g) => format!("cs={} direct groups={g:?}", self.program.name),
                    DispatchArgs::Indirect(batch) => format!(
                        "cs={} indirect max={} count={} guarded={}",
                        self.program.name, batch.max, batch.count.is_some(), guard_staging.is_some(),
                    ),
                })
            };
            if let Some(profile) = &mut split {
                profile.drain(device, cmd, "split: before");
            }
            if super::net_diag::on() {
                let groups = match &self.args {
                    DispatchArgs::Direct(groups) => Some(*groups),
                    DispatchArgs::Indirect(_) => None,
                };
                super::net_diag::dispatch(&self.device, cmd, &self.program.name, groups, &self.push);
            }
            // Repeated: as it is, with a pipeline built now without the cache,
            // with its input on the card, and as it is again.
            const RUNS: [&str; 3] = ["split: first", "split: fresh pipeline", "split: input on card"];
            let runs = if split.is_some() && super::world_profile::repeats(&self.program.name) { 4 } else { 1 };
            for run in 0..runs {
                if run > 0 && let Some(profile) = &mut split {
                    profile.mark_static(device, cmd, super::world_profile::OpKind::Compute, RUNS[run - 1], 1);
                    if run == 1 {
                        eprintln!("oldwolf split | cs={} args={:x?} push={:x?}", self.program.name, self.direct_groups(), self.push);
                        if let Some(fresh) = self.program.fresh_pipeline() {
                            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, fresh);
                        }
                    } else {
                        device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
                    }
                    profile.drain(device, cmd, "split: between");
                    if let Some(moved) = moved.as_ref().filter(|_| run > 1) {
                        moved.point(device, cmd, run == 2);
                        profile.drain(device, cmd, "split: records");
                    }
                }
                match (direct_clamped, guarded_indirect) {
                    (Some([gx, gy, gz]), _) => {
                        if gx > 0 && gy > 0 && gz > 0 {
                            let dispatch_x = if pack64_active { gx.div_ceil(2) } else { gx };
                            device.cmd_dispatch(cmd, dispatch_x, gy, gz);
                        }
                    }
                    (_, Some((handle, offset, count, stride))) => {
                        for index in 0..count {
                            device.cmd_dispatch_indirect(cmd, handle, offset + u64::from(index) * u64::from(stride));
                        }
                    }
                    _ => unreachable!("indirect dispatch has a resolved buffer"),
                }
            }
            if let Some(capture) = &ray_diag {
                capture.after(device, cmd);
                if capture.pipeline().is_some() {
                    recording.invalidate_compute_state();
                }
            }
            if let (Some(c), Some(act)) = (self.octa_diag.as_deref(), octa_cull) {
                c.record_post(device, cmd, act);
            }
            if super::value_diag::wants(&self.program.name) {
                let mut taken = Vec::new();
                images.note_storage_images(|i| taken.push((true, i.clone())));
                images.note_read_images(|i| taken.push((false, i.clone())));
                super::value_diag::record(&self.device.gpu, device, cmd, &self.program.name, frame, taken);
            }
            if let Some(fill_uint) = cs_fill_after(&self.program.name) {
                let mut targets: Vec<(vk::Image, vk::Format, vk::ImageAspectFlags)> = Vec::new();
                images.note_storage_images(|img| targets.push((img.image, img.format, img.aspect)));
                if !targets.is_empty() {
                    let mb = [vk::MemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                        .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
                    device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&mb));
                    for (image, format, aspect) in &targets {
                        if !aspect.contains(vk::ImageAspectFlags::COLOR) {
                            continue;
                        }
                        let name = format!("{format:?}");
                        let value = if name.ends_with("_UINT") || name.ends_with("_SINT") {
                            vk::ClearColorValue { uint32: [fill_uint; 4] }
                        } else {
                            vk::ClearColorValue { float32: [1.0; 4] }
                        };
                        let range = vk::ImageSubresourceRange::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .level_count(vk::REMAINING_MIP_LEVELS)
                            .layer_count(vk::REMAINING_ARRAY_LAYERS);
                        device.cmd_clear_color_image(cmd, *image, vk::ImageLayout::GENERAL, &value, &[range]);
                    }
                    device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&mb));
                    static LOGGED: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
                    let mut seen = LOGGED.lock().unwrap_or_else(|e| e.into_inner());
                    if !seen.iter().any(|s| s == &self.program.name) {
                        seen.push(self.program.name.clone());
                        let list: Vec<String> = targets.iter().map(|t| format!("{:?}", t.1)).collect();
                        eprintln!("oldwolf cs fill-after | program={} uint={fill_uint} targets={list:?}", self.program.name);
                    }
                }
            }
            if let Some(ambient) = self.ambient {
                self.device.ambient.record_after(&self.device, cmd, ambient, batch_images, recording.sparks_follow);
                recording.invalidate_compute_state();
            }
            if let Some(lost) = &self.missed_reflections {
                self.device.missed_reflections.record(&self.device, cmd, lost, batch_images);
                recording.invalidate_compute_state();
            }
            if let Some(rays) = &self.probe_rays {
                self.device.probe_rays.record(&self.device, cmd, rays, batch_images);
                recording.invalidate_compute_state();
            }
            if trace_depth && let Some(p) = profile.as_deref_mut() {
                p.mark_static(device, cmd, super::world_profile::OpKind::Other, "depth dispatch", 1);
            }
            images.finish_depth_writes(cmd, recording, initialized)?;
            if recording.compute_bind_reuse && let Some(profile) = profile {
                profile.compute_binds(self.program.threads, self.push.len(), binds);
            }
            (guard_staging, ray_diag)
        };
        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if n <= 4 || n.is_power_of_two() {
            let (u, w, r) = images.counts();
            println!(
                "oldwolf native dispatch recorded | n={n} program={} uploads={u} written={w} read={r}",
                self.program.name
            );
        }
        Ok(RecordedNative { images, _indirect: indirect, _guard_staging: guard_staging, _mesh: Vec::new(), ray_diag })
    }
}

/// DispatchX flag: the counts are threads, not groups (console dispatch
/// initiator "use thread dimensions").
const THREAD_DIMENSIONS: u32 = 0x20;

/// `OLDWOLF_THREAD_DIMENSIONS=0`: such dispatches fail the list, as before.
fn thread_dimensions() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_THREAD_DIMENSIONS").is_none_or(|v| v != "0"))
}

pub(super) unsafe extern "system" fn dispatch_x(this: This, x: u32, y: u32, z: u32, flags: u32) {
    // Other initiator bits (0x8000 seen with it) change nothing here.
    if flags & THREAD_DIMENSIONS != 0 && thread_dimensions() {
        let size = {
            let list = unsafe { &*this.cast::<List>() };
            let state = list.state.lock().unwrap_or_else(|e| e.into_inner());
            match state.pipeline.as_ref().map(|p| &p.program) {
                Some(Program::Native(program)) => program.threads,
                _ => [1, 1, 1],
            }
        };
        let groups = |n: u32, s: u32| n.div_ceil(s.max(1));
        unsafe { dispatch(this, groups(x, size[0]), groups(y, size[1]), groups(z, size[2])) };
        return;
    }
    if flags != 0 {
        let list = unsafe { &*this.cast::<List>() };
        let mut state = list.state.lock().unwrap_or_else(|e| e.into_inner());
        state.error = Some(com::NOT_IMPLEMENTED);
        eprintln!("oldwolf DispatchX flags pending | flags={flags:#x}");
        return;
    }
    unsafe { dispatch(this, x, y, z) };
}

/// Replay the original compute container through the title's COM entry
/// points and compare the native readback to the standalone shader probe.
pub(crate) fn verify(game_shader: &std::path::Path, title_shape: bool) -> Result<()> {
    use super::{
        ALLOCATOR, Allocator, BufferView, DEVICE11, HEAP, HeapProperties, LIST, QUEUE, Queue,
        QueueDesc, RESOURCE, Resource, ResourceDesc, VERSION, ViewHeap, ViewHeapDesc, abi_method,
        clear_rtv, close_list, create_allocator, create_committed, create_list, create_queue,
        create_rtv, create_view_heap, execute, gpu_address, removed, transfer,
    };
    use crate::metrics::Sample;

    fn raw<T: com::Object>(reference: &Ref<T>) -> This {
        (&**reference as *const T).cast_mut().cast()
    }

    unsafe fn make<T: com::Object>(call: impl FnOnce(*mut This) -> HResult) -> Result<Ref<T>> {
        let mut pointer = ptr::null_mut();
        let status = call(&mut pointer);
        ensure!(status == com::OK, "LUT ABI object returned {status:#x}");
        let reference =
            unsafe { Ref::borrow_raw(pointer) }.context("LUT ABI object is null or foreign")?;
        unsafe { com::release::<T>(pointer) };
        Ok(reference)
    }

    let bytecode = std::fs::read(game_shader).context("read original menu LUT container")?;
    let native_code = std::fs::read(game_shader.with_extension("gfx10"))
        .context("read the original LUT native stage extracted from the same package")?;
    let root_dxbc = crate::binding::lut_root_fixture()?;
    let (side, depth) = if title_shape {
        (33usize, 33usize)
    } else {
        (8, 1)
    };
    let pitch = (8 * side).next_multiple_of(256);
    let readback_bytes = pitch * side * depth;
    let begin = Sample::begin();
    unsafe {
        let device_open = std::time::Instant::now();
        let device = make::<Device>(|out| super::create(ptr::null(), &VERSION, &DEVICE11, out))?;
        let device_open = device_open.elapsed();
        let prepare = std::time::Instant::now();
        let dev = raw(&device);
        let root = make::<root::Signature>(|out| {
            root::create(dev, 0, root_dxbc.as_ptr(), root_dxbc.len(), &root::IID, out)
        })?;
        #[repr(C)]
        struct Stream {
            root_tag: u64,
            root: This,
            shader_tag: u64,
            shader: Code,
        }
        let code = Code {
            data: bytecode.as_ptr(),
            bytes: bytecode.len(),
        };
        let record = Stream {
            root_tag: 0,
            root: raw(&root),
            shader_tag: 6,
            shader: code,
        };
        let desc = StreamDescription {
            bytes: size_of::<Stream>(),
            subobjects: (&raw const record).cast(),
        };
        type CreateStream = unsafe extern "system" fn(
            This,
            *const StreamDescription,
            *const Iid,
            *mut This,
        ) -> HResult;
        type CreateCompute = unsafe extern "system" fn(
            This,
            *const ComputeDescription,
            *const Iid,
            *mut This,
        ) -> HResult;
        type CreateComputeX = unsafe extern "system" fn(
            This,
            *const ComputeDescription,
            u32,
            *const c_void,
            *const Iid,
            *mut This,
        ) -> HResult;
        let stream: CreateStream = abi_method(dev, 86);
        let compute: CreateCompute = abi_method(dev, 11);
        let compute_x: CreateComputeX = abi_method(dev, 62);
        let stream_pipeline = make::<Pipeline>(|out| stream(dev, &desc, &IID, out))?;
        let compute_desc = ComputeDescription {
            root: raw(&root),
            shader: code,
        };
        let direct_pipeline = make::<Pipeline>(|out| compute(dev, &compute_desc, &IID, out))?;
        let x_pipeline =
            make::<Pipeline>(|out| compute_x(dev, &compute_desc, 0, ptr::null(), &IID, out))?;
        let native_pipeline =
            make::<Pipeline>(|out| native::native_lut_fixture(dev, raw(&root), &native_code, out))?;
        ensure!(
            Arc::ptr_eq(stream_pipeline.compute()?, native_pipeline.compute()?),
            "slot 67 selected a different native shader pipeline"
        );
        ensure!(
            Arc::ptr_eq(stream_pipeline.compute()?, direct_pipeline.compute()?)
                && Arc::ptr_eq(direct_pipeline.compute()?, x_pipeline.compute()?),
            "identical compute recipes created different native pipelines"
        );
        let queue = make::<Queue>(|out| {
            create_queue(
                dev,
                &QueueDesc {
                    kind: 0,
                    priority: 0,
                    flags: 0,
                    nodes: 1,
                },
                &QUEUE,
                out,
            )
        })?;
        let allocator = make::<Allocator>(|out| create_allocator(dev, 0, &ALLOCATOR, out))?;
        let list = make::<List>(|out| {
            create_list(dev, 0, 0, raw(&allocator), ptr::null_mut(), &LIST, out)
        })?;
        let lst = raw(&list);
        let heap = |kind, count, flags| {
            make::<ViewHeap>(|out| {
                create_view_heap(
                    dev,
                    &ViewHeapDesc {
                        kind,
                        count,
                        flags,
                        nodes: 1,
                    },
                    &HEAP,
                    out,
                )
            })
        };
        let views = heap(0, 4, 1)?;
        let rtv = heap(2, 1, 0)?;
        let resource = |heap, desc| {
            make::<Resource>(|out| {
                create_committed(dev, &heap, 0, &desc, 0, ptr::null(), &RESOURCE, out)
            })
        };
        let heap_props = HeapProperties {
            kind: 1,
            cpu_pages: 0,
            pool: 0,
            creation_nodes: 1,
            visible_nodes: 1,
        };
        let image = ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 2,
            height: 2,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 2,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 1,
        };
        let volume_desc = ResourceDesc {
            dimension: 4,
            width: side as u64,
            height: side as u32,
            depth_or_array_size: depth as u16,
            format: 10,
            flags: 4,
            ..image
        };
        let buffer = |kind, width| {
            resource(
                HeapProperties { kind, ..heap_props },
                ResourceDesc {
                    dimension: 1,
                    width,
                    height: 1,
                    format: 0,
                    flags: 0,
                    layout: 1,
                    ..image
                },
            )
        };
        // D3D constant views carry a 256-byte-aligned extent.
        let settings = buffer(2, 256)?;
        let scale = buffer(2, 2816)?;
        let result = buffer(3, readback_bytes as u64)?;
        let mapped = |res: &Resource| {
            res.buffer()
                .and_then(BufferView::mapping)
                .map(|ptr| ptr.as_ptr().cast::<u8>())
                .context("fixture buffer not mapped")
        };
        mapped(&settings)?.write_bytes(0, 256);
        let scalars = mapped(&scale)?;
        scalars.write_bytes(0, 2816);
        scalars.add(114 * 16).cast::<f32>().write(1.0 / 32.0);
        let output = mapped(&result)?;
        output.write_bytes(0xff, readback_bytes);
        type SetObject = unsafe extern "system" fn(This, This);
        type SetHeaps = unsafe extern "system" fn(This, u32, *const This);
        type SetTable = unsafe extern "system" fn(This, u32, u64);
        type ImageSrv = unsafe extern "system" fn(This, This, *const [u32; 10], u64);
        type ImageUav = unsafe extern "system" fn(This, This, This, *const [u32; 10], u64);
        type Cbv = unsafe extern "system" fn(This, *const [u32; 4], u64);
        type DispatchX = unsafe extern "system" fn(This, u32, u32, u32, u32);
        let srv: ImageSrv = abi_method(dev, 18);
        let uav: ImageUav = abi_method(dev, 19);
        let cbv: Cbv = abi_method(dev, 17);
        let set_root: SetObject = abi_method(lst, 33);
        let set_pipeline: SetObject = abi_method(lst, 25);
        let set_heaps: SetHeaps = abi_method(lst, 32);
        let set_table: SetTable = abi_method(lst, 35);
        let dispatch: DispatchX = abi_method(lst, 80);
        let table = views.start;
        let mut backing = Vec::new();
        let volume = if title_shape {
            type Placed = unsafe extern "system" fn(This, *const ResourceDesc, *const u32, u64);
            let placed_srv: Placed = abi_method(dev, 70);
            let placed_uav: Placed = abi_method(dev, 71);
            let input = ResourceDesc {
                layout: 0x105,
                flags: 0,
                ..image
            };
            let volume = ResourceDesc {
                layout: 0x105,
                ..volume_desc
            };
            let place = |call: Placed,
                         desc: &ResourceDesc,
                         words: [u32; 10],
                         handle|
             -> Result<Ref<Resource>> {
                let size = super::placed::console_texture(desc)?.size;
                let memory = buffer(2, size)?;
                mapped(&memory)?.write_bytes(0, size as usize);
                let address = gpu_address(raw(&memory));
                let mut view = [0u32; 16];
                view[..10].copy_from_slice(&words);
                view[10] = address as u32;
                view[11] = (address >> 32) as u32;
                call(dev, desc, view.as_ptr(), handle);
                backing.push(memory);
                let Some(Slot::Image(view)) = super::descriptors::slot_at(&device, handle) else {
                    bail!("placed LUT descriptor at {handle:#x} was not authored");
                };
                Ok(view.resource.clone())
            };
            let mut place = place;
            place(placed_srv, &input, [2, 4, 5768, 0, 0, 1, 0, 0, 0, 0], table)?;
            place(
                placed_uav,
                &volume,
                [10, 8, 0, 0, u32::MAX, 0, 0, 0, 0, 0],
                table + 32,
            )?
        } else {
            let source = resource(heap_props, image)?;
            let volume = resource(heap_props, volume_desc)?;
            create_rtv(dev, raw(&source), ptr::null(), rtv.start);
            clear_rtv(lst, rtv.start, &[0.0; 4], 0, ptr::null());
            srv(dev, raw(&source), ptr::null(), table);
            uav(dev, raw(&volume), ptr::null_mut(), ptr::null(), table + 32);
            volume
        };
        // The volatile CBV at slot 3 is replaced after the command list closes.
        for (index, resource) in [&settings, &settings].into_iter().enumerate() {
            let address = gpu_address(raw(resource));
            cbv(
                dev,
                &[
                    address as u32,
                    (address >> 32) as u32,
                    resource.desc.width as u32,
                    0,
                ],
                table + 64 + 32 * index as u64,
            );
        }
        set_root(lst, raw(&root));
        set_pipeline(lst, raw(&native_pipeline));
        set_heaps(lst, 1, &raw(&views));
        set_table(lst, 1, table);
        let groups = side.div_ceil(8) as u32;
        dispatch(lst, groups, groups, depth as u32, 0);
        transfer::volume_readback(lst, &volume, &result)?;
        ensure!(close_list(lst) == com::OK, "LUT list recording failed");
        type QueueFence = unsafe extern "system" fn(This, This, u64) -> HResult;
        type CpuFence = unsafe extern "system" fn(This, u64) -> HResult;
        let wait: QueueFence = abi_method(raw(&queue), 17);
        let signal: QueueFence = abi_method(raw(&queue), 16);
        let gate = make::<crate::fence::Fence>(|out| {
            crate::fence::create(dev, 0, 0, &crate::fence::IID, out)
        })?;
        let done = make::<crate::fence::Fence>(|out| {
            crate::fence::create(dev, 0, 0, &crate::fence::IID, out)
        })?;
        let cpu_signal: CpuFence = abi_method(raw(&gate), 10);
        let prepare = prepare.elapsed();
        let measurement = Sample::begin();
        ensure!(
            wait(raw(&queue), raw(&gate), 1) == com::OK,
            "LUT wait rejected"
        );
        execute(raw(&queue), 1, &lst);
        ensure!(
            signal(raw(&queue), raw(&done), 1) == com::OK && done.value() == 0,
            "LUT completion escaped the forward wait"
        );
        ensure!(
            output.read() == 0xff,
            "LUT output was copied before the wait completed"
        );
        let address = gpu_address(raw(&scale));
        cbv(
            dev,
            &[
                address as u32,
                (address >> 32) as u32,
                scale.desc.width as u32,
                0,
            ],
            table + 96,
        );
        ensure!(
            cpu_signal(raw(&gate), 1) == com::OK && done.value() == 1,
            "LUT producer did not release the ready queue"
        );
        ensure!(removed(dev) == com::OK, "LUT submission failed");
        let totals = device
            .native_queue
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .totals;
        measurement.print(
            "retail-menu-LUT-submit",
            totals.batches,
            totals.gpu,
            totals.record,
            totals.submit_wait,
        );
        let verify = std::time::Instant::now();
        let pixels = |x: usize, y: usize, z: usize| {
            output
                .add((z * side + y) * pitch + x * 8)
                .cast::<[u16; 4]>()
                .read()
        };
        let first = pixels(0, 0, 0);
        let last = pixels(side - 1, side - 1, depth - 1);
        let expected_last = if title_shape {
            [0x3c00; 4]
        } else {
            [0x3300, 0x3300, 0x0037, 0x3c00]
        };
        ensure!(
            first == [0x0037, 0x0037, 0x0037, 0x3c00]
                && last == expected_last
                && pixels(7, 7, 0) == [0x3300, 0x3300, 0x0037, 0x3c00]
                && (0..depth).all(|z| (0..side).all(|y| (0..side).all(|x| {
                    let pixel = pixels(x, y, z);
                    pixel[3] == 0x3c00
                        && pixel[..3].iter().all(|channel| channel & 0x7c00 != 0x7c00)
                }))),
            "retail LUT readback differs from the fixture, first {first:04x?}, last {last:04x?}"
        );
        let verify = verify.elapsed();
        begin.print(
            "retail-menu-LUT-full",
            totals.batches,
            totals.gpu,
            totals.record,
            totals.submit_wait,
        );
        println!(
            "oldwolf LUT probe phases | device-open-ms={:.3} fixture-prepare-ms={:.3} cpu-verify-ms={:.3}",
            device_open.as_secs_f64() * 1000.0,
            prepare.as_secs_f64() * 1000.0,
            verify.as_secs_f64() * 1000.0,
        );
        println!(
            "oldwolf retail LUT verified | original container, pipeline stream, volatile root table, queued native dispatch | groups={groups}x{groups}x{depth} texels={} first={first:04x?} last={last:04x?}",
            side * side * depth,
        );
    }
    Ok(())
}

/// `OLDWOLF_FAST_DISPATCH_RECORD=1` (default OFF): deduplicate compute
/// pipeline / bindless set / push constant binds across dispatches in a command
/// buffer, reuse barrier & `Images::prepare` scratch buffers, cache steady-state
/// writable UAV readiness in `BatchImages`, and early-out `writeback` hooks.
pub(super) fn fast_dispatch_record() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    #[cfg(test)]
    if let Some(v) = TEST_FAST_DISPATCH_RECORD.with(std::cell::Cell::get) {
        return v;
    }
    *ON.get_or_init(|| std::env::var_os("OLDWOLF_FAST_DISPATCH_RECORD").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    static TEST_FAST_DISPATCH_RECORD: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(super) fn set_test_fast_dispatch_record(val: Option<bool>) {
    TEST_FAST_DISPATCH_RECORD.with(|c| c.set(val));
}

pub(super) fn cs_fill_after_enabled() -> bool {
    !cs_fill_after_config().0.is_empty()
}

fn cs_fill_after_config() -> &'static (Vec<String>, u32) {
    static LIST: std::sync::OnceLock<(Vec<String>, u32)> = std::sync::OnceLock::new();
    LIST.get_or_init(|| {
        let list = std::env::var("OLDWOLF_FILL_AFTER_CS")
            .unwrap_or_default()
            .split(',')
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect();
        let value = std::env::var("OLDWOLF_FILL_AFTER_CS_UINT")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(255);
        (list, value)
    })
}

/// Debug experiment: `OLDWOLF_FILL_AFTER_CS=hash,hash` clears every storage
/// image those compute programs write to white right after the dispatch
/// (float 1.0, integer `OLDWOLF_FILL_AFTER_CS_UINT`, default 255).
fn cs_fill_after(name: &str) -> Option<u32> {
    let (list, value) = cs_fill_after_config();
    if list.is_empty() {
        return None;
    }
    let name = name.to_ascii_lowercase();
    list.iter().any(|h| name.starts_with(h.as_str())).then_some(*value)
}
