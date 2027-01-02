use anyhow::{Context, Result, ensure};
use ash::vk::{self, AccessFlags2 as A, PipelineStageFlags2 as S};

use super::super::{
    clear_test_device_caches, freeing, reserved, resolve, section_opened,
    tests::{FORCE, SERIAL, TestSection},
    view_mapped, view_unmapping,
};
use super::*;
use crate::guest::core_textures;

/// Submits through the real path (binds, then work that waits for them).
pub(super) struct Card {
    pub(super) gpu: Arc<Gpu>,
    out: Buffer,
    pub(super) pool: vk::CommandPool,
    pub(super) command: vk::CommandBuffer,
    pub(super) fence: vk::Fence,
}

impl Card {
    pub(super) fn new(gpu: &Arc<Gpu>, bytes: usize) -> Result<Card> {
        let d = &gpu.device;
        // SAFETY: test-owned objects, destroyed in `close`.
        let (pool, command, fence) = unsafe {
            let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family), None)?;
            let info = vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1);
            (pool, d.allocate_command_buffers(&info)?[0], d.create_fence(&vk::FenceCreateInfo::default(), None)?)
        };
        let out = Buffer::new(gpu, bytes as u64, crate::memory::Placement::Mapped)?;
        Ok(Card { gpu: gpu.clone(), out, pool, command, fence })
    }

    pub(super) fn run(&self, record: impl FnOnce(vk::CommandBuffer)) -> Result<()> {
        let d = &self.gpu.device;
        // SAFETY: waited for before the next use.
        unsafe {
            d.reset_command_pool(self.pool, vk::CommandPoolResetFlags::empty())?;
            d.begin_command_buffer(self.command, &vk::CommandBufferBeginInfo::default())?;
            record(self.command);
            let barrier = [vk::MemoryBarrier2::default()
                .src_stage_mask(S::ALL_COMMANDS)
                .src_access_mask(A::MEMORY_WRITE)
                .dst_stage_mask(S::HOST)
                .dst_access_mask(A::HOST_READ)];
            d.cmd_pipeline_barrier2(self.command, &vk::DependencyInfo::default().memory_barriers(&barrier));
            d.end_command_buffer(self.command)?;
            let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(self.command)];
            crate::copy_backing::submit(&self.gpu, &commands, self.fence)?;
            d.wait_for_fences(&[self.fence], true, u64::MAX)?;
            d.reset_fences(&[self.fence])?;
        }
        Ok(())
    }

    /// `pages` of the sparse buffer, one after the other.
    pub(super) fn read(&self, from: &Buffer, pages: &[usize]) -> Result<Vec<u8>> {
        let parts: Vec<_> = pages
            .iter()
            .enumerate()
            .map(|(i, &p)| vk::BufferCopy { src_offset: (p * PAGE) as u64, dst_offset: (i * PAGE) as u64, size: PAGE as u64 })
            .collect();
        // SAFETY: both buffers live through the wait.
        self.run(|c| unsafe { self.gpu.device.cmd_copy_buffer(c, from.handle, self.out.handle, &parts) })?;
        let base = self.out.mapping().context("mapped")?.as_ptr() as *const u8;
        // SAFETY: the copy is done and seen by the host.
        Ok(unsafe { std::slice::from_raw_parts(base, pages.len() * PAGE) }.to_vec())
    }

    pub(super) fn close(self) {
        // SAFETY: test teardown, nothing else on this device.
        unsafe {
            let _ = self.gpu.device.device_wait_idle();
            self.gpu.device.destroy_fence(self.fence, None);
            self.gpu.device.destroy_command_pool(self.pool, None);
        }
    }
}

pub(super) fn on(frame: u32) {
    TEST_FRAME.store(frame, SeqCst);
    TEST_SWITCH.store(2, SeqCst);
}

pub(super) fn next_frame() {
    TEST_FRAME.fetch_add(1, SeqCst);
}

/// Nothing of a test stays: the statics hold its device.
pub(super) fn clear(gpu: &Gpu) {
    own::clear(gpu);
    // SAFETY: test teardown.
    unsafe {
        let _ = gpu.device.device_wait_idle();
    }
    {
        let mut guard = lock(&HOT);
        let hot = &mut *guard;
        for slot in 0..hot.slots.len() {
            hot.let_go(slot as u32, Cause::Off);
        }
        hot.blocks = [const { None }; MAX_BLOCKS];
        count_held(&hot.blocks);
        hot.slots.clear();
        hot.flight = None;
        hot.going.clear();
        hot.replaced.clear();
        hot.compare = None;
    }
    if let Some(worker) = lock(&WORKER).take() {
        // SAFETY: idle, see above.
        unsafe { gpu.device.destroy_command_pool(worker.pool, None) };
    }
    for word in &LEAVERS {
        word.store(0, SeqCst);
    }
    RETURNS.store(false, SeqCst);
    READY.store(false, SeqCst);
    FLIGHT_VALUE.store(0, SeqCst);
    DEVICE.store(0, SeqCst);
    lock(&TOUCHED).clear();
    lock(&WIDE).clear();
    TEST_SWITCH.store(0, SeqCst);
    TEST_FRAME.store(0, SeqCst);
    TEST_ROOM.store(0, SeqCst);
    TEST_POOLS.store(0, SeqCst);
    lock(&POOLS).clear();
    BROKEN.store(false, SeqCst);
}

pub(super) fn bound() -> usize {
    lock(&HOT).slots.iter().flatten().filter(|m| m.is_bound()).count()
}

fn is_bound(address: usize) -> bool {
    lock(&HOT).slots.iter().flatten().any(|m| m.is_armed() && m.faces.iter().any(|f| f.bound && f.start() == address))
}

fn left(cause: Cause) -> u64 {
    LEFT[cause as usize].load(SeqCst)
}

pub(super) fn read_pages(base: usize, pages: std::ops::Range<usize>) {
    used(pages.map(|p| ((base + p * PAGE + 64) as u64, 4096, false)));
}

/// Writes a page's bytes past its protection, as a view of ours would.
fn write_home(address: usize, at: usize, byte: u8) {
    let hot = lock(&HOT);
    let m = hot.slots.iter().flatten().find(|m| m.start() == address).expect("held");
    // SAFETY: inside the page; the import's own view is writable.
    unsafe { (m.home.bytes().expect("a view") as *mut u8).add(at).write_volatile(byte) };
}

pub(super) fn fill(section: &TestSection, seed: usize) {
    for (i, byte) in section.title().iter_mut().enumerate() {
        *byte = (i.wrapping_mul(seed) >> 7 ^ i) as u8;
    }
}

#[test]
fn gpu_hot_pages_move_into_vram_and_come_home() -> Result<()> {
    let _serial = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
    FORCE.with(|f| f.set(true));
    let gpu = Gpu::open()?;
    ensure!(gpu.sparse_binding, "device has no sparse binding on the main queue");
    const PAGES: usize = 64;
    let (a, b) = (TestSection::new(PAGES * PAGE)?, TestSection::new(PAGES * PAGE)?);
    fill(&a, 7919);
    fill(&b, 104_729);
    let base = a.title().as_ptr() as usize;
    section_opened(a.handle, (PAGES * PAGE) as u64, true);
    section_opened(b.handle, (PAGES * PAGE) as u64, true);
    reserved(base, PAGES * PAGE);
    view_mapped(base, PAGES * PAGE, a.handle, 0);
    let (buffer, offset) = resolve(&gpu, base as u64, (PAGES * PAGE) as u64).context("resolve")?;
    assert_eq!(offset, 0);
    let card = Card::new(&gpu, PAGES * PAGE)?;
    let all: Vec<usize> = (0..PAGES).collect();
    let page = |p: usize| p * PAGE..(p + 1) * PAGE;

    on(1000);
    let round = |n: usize| -> Result<()> {
        for _ in 0..n {
            read_pages(base, 0..PAGES);
            step(&gpu);
            card.read(&buffer, &[0])?;
            step(&gpu);
            next_frame();
        }
        Ok(())
    };
    // Not before it was quiet for a while, then all of it.
    round(8)?;
    assert_eq!(bound(), 0, "moved too early");
    round(30)?;
    assert_eq!(bound(), PAGES, "refused {:?}", REFUSED);
    assert!(card.read(&buffer, &all)? == a.title(), "the copy is not what the title has");

    // The card reads the copy: it does not see a change nobody told of, and
    // the check finds that one.
    write_home(base + 5 * PAGE, 77, 0xE7);
    let was = card.read(&buffer, &[5])?[77];
    assert_ne!(was, 0xE7, "the card still reads system memory");
    let found = UNSEEN_CPU.load(SeqCst);
    let bad_card = UNSEEN_CARD.load(SeqCst);
    round(8)?;
    assert_eq!(UNSEEN_CPU.load(SeqCst), found + 1);
    assert_eq!(card.read(&buffer, &[5])?[77], 0xE7, "home after the check");
    // One such write is enough: all home, and nothing moves again.
    round(40)?;
    assert!(BROKEN.load(SeqCst));
    assert_eq!((bound(), OURS_ALL.load(SeqCst)), (0, 0));
    BROKEN.store(false, SeqCst);
    round(60)?;
    assert_eq!(bound(), PAGES, "refused {REFUSED:?}");

    // The CPU writes: it faults once, and the next work sees it.
    let faults = left(Cause::Cpu);
    a.title()[7 * PAGE + 3] = 0xAA;
    a.title()[7 * PAGE + 9000] = 0xAB;
    assert_eq!(left(Cause::Cpu), faults + 1);
    assert!(card.read(&buffer, &[7])? == a.title()[page(7)]);
    assert!(!is_bound(base + 7 * PAGE));

    // The kernel writes: it is told of first, and nothing moves meanwhile.
    core_textures::host_write(base + 8 * PAGE + 100, 5000, Some(true));
    assert!(is_writable(base + 8 * PAGE));
    a.title()[8 * PAGE + 200] = 0x11;
    round(40)?;
    assert!(!is_bound(base + 8 * PAGE), "moved under a write");
    a.title()[8 * PAGE + 201] = 0x12;
    core_textures::host_write(base + 8 * PAGE + 100, 5000, Some(false));
    assert!(card.read(&buffer, &[8])? == a.title()[page(8)]);

    // The card writes: into the title's memory, not into the copy.
    let at = base + 10 * PAGE;
    assert!(is_bound(at));
    used([(at as u64, 256, true)].into_iter());
    // SAFETY: inside the buffer.
    card.run(|c| unsafe { gpu.device.cmd_fill_buffer(c, buffer.handle, (10 * PAGE) as u64, 256, 0x5C5C_5C5C) })?;
    assert!(a.title()[10 * PAGE..10 * PAGE + 256].iter().all(|&b| b == 0x5C), "written into the copy");
    assert!(card.read(&buffer, &[10])? == a.title()[page(10)]);

    // The title maps something else there.
    view_unmapping(base + 12 * PAGE, PAGE);
    view_mapped(base + 12 * PAGE, PAGE, b.handle, 2 * PAGE as u64);
    assert!(card.read(&buffer, &[12])? == b.title()[page(2)], "still what was there before");
    round(40)?;
    assert!(is_bound(base + 12 * PAGE), "the new page moves too: {REFUSED:?}");
    assert!(card.read(&buffer, &[12])? == b.title()[page(2)]);

    // A second view of the same memory: the old copy goes, one for both comes.
    view_unmapping(base + 14 * PAGE, PAGE);
    view_mapped(base + 14 * PAGE, PAGE, a.handle, 15 * PAGE as u64);
    assert!(card.read(&buffer, &[14, 15])? == [&a.title()[page(15)], &a.title()[page(15)]].concat());
    round(60)?;
    assert!(is_bound(base + 14 * PAGE) && is_bound(base + 15 * PAGE), "one copy for both {REFUSED:?}");
    assert!(card.read(&buffer, &[14])? == a.title()[page(15)]);

    // A texture watches its pages by the same protection.
    let at = base + 20 * PAGE;
    assert!(is_bound(at));
    let watch = core_textures::watch(at as u64, 2 * PAGE as u64).context("a watch over a moved page")?;
    round(100)?;
    assert!(!is_bound(at) && !is_bound(at + PAGE), "moved under a watch");
    drop(watch);

    // A descriptor to write it, whoever may use it: home while it is there.
    let at = base + 30 * PAGE;
    assert!(is_bound(at) && is_bound(at + PAGE) && is_bound(at + 2 * PAGE));
    writable(at as u64 + 100, PAGE as u64, true);
    writable(at as u64 + 100, PAGE as u64, true);
    round(200)?;
    writable(at as u64 + 100, PAGE as u64, false);
    round(200)?;
    assert!(!is_bound(at) && !is_bound(at + PAGE), "moved under a descriptor to write it");
    assert!(is_bound(at + 2 * PAGE));
    writable(at as u64 + 100, PAGE as u64, false);
    round(40)?;
    assert!(!is_bound(at), "too soon after it");
    round(400)?;
    assert!(is_bound(at) && is_bound(at + PAGE), "refused {REFUSED:?}");
    assert!(WRITABLE.iter().all(|part| lock(part).is_empty()));

    // Off: all home, all memory given back, all pages writable.
    TEST_SWITCH.store(1, SeqCst);
    for _ in 0..6 {
        step(&gpu);
        card.read(&buffer, &[0])?;
    }
    step(&gpu);
    assert_eq!((bound(), OURS_ALL.load(SeqCst)), (0, 0));
    assert!(lock(&HOT).blocks.iter().all(Option::is_none), "blocks stay");
    for p in 0..PAGES {
        assert!(is_writable(base + p * PAGE), "page {p} stays read-only");
    }
    let now = card.read(&buffer, &all)?;
    for p in (0..PAGES).filter(|p| ![12, 14].contains(p)) {
        assert!(now[page(p)] == a.title()[page(p)], "page {p}");
    }
    assert_eq!(UNSEEN_CARD.load(SeqCst), bad_card);

    view_unmapping(base, PAGES * PAGE);
    freeing(base, 0);
    super::super::flush_binds(&gpu);
    clear(&gpu);
    card.close();
    drop(buffer);
    clear_test_device_caches();
    FORCE.with(|f| f.set(false));
    Ok(())
}

/// Threads write pages at random (faults, notices, the card, remaps) while
/// the worker moves them; whatever the card reads must be what was written
/// last.
#[test]
fn gpu_hot_pages_stress() -> Result<()> {
    let _serial = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
    FORCE.with(|f| f.set(true));
    let gpu = Gpu::open()?;
    ensure!(gpu.sparse_binding, "device has no sparse binding on the main queue");
    const PAGES: usize = 192;
    let (a, b) = (TestSection::new(PAGES * PAGE)?, TestSection::new(PAGES * PAGE)?);
    fill(&a, 31);
    fill(&b, 131);
    let (base, other) = (a.title().as_ptr() as usize, b.title().as_ptr() as usize);
    section_opened(a.handle, (PAGES * PAGE) as u64, true);
    section_opened(b.handle, (PAGES * PAGE) as u64, true);
    reserved(base, PAGES * PAGE);
    view_mapped(base, PAGES * PAGE, a.handle, 0);
    let (buffer, _) = resolve(&gpu, base as u64, (PAGES * PAGE) as u64).context("resolve")?;
    let card = Card::new(&gpu, 16 * PAGE)?;
    // A page's lock keeps writers out while the card reads it. `true`: these
    // addresses show section b now.
    let pages: Vec<Mutex<bool>> = (0..PAGES).map(|_| Mutex::new(false)).collect();
    let done = AtomicBool::new(false);
    let next = |state: &mut u64| {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state as usize
    };
    on(1000);
    let moves = MOVES.load(SeqCst);
    let (cpu, host, remap) = (left(Cause::Cpu), left(Cause::Host), left(Cause::Remap));
    let (bad_cpu, bad_card) = (UNSEEN_CPU.load(SeqCst), UNSEEN_CARD.load(SeqCst));
    let result = std::thread::scope(|scope| -> Result<usize> {
        scope.spawn(|| {
            while !done.load(SeqCst) {
                step(&gpu);
                std::thread::yield_now();
            }
        });
        for thread in 0..3u64 {
            let (pages, done, next) = (&pages, &done, &next);
            scope.spawn(move || {
                let mut random = 0x9E37 + thread * 7717;
                while !done.load(SeqCst) {
                    // Most pages are left alone long enough to move.
                    let p = if next(&mut random) % 8 != 0 { next(&mut random) % 24 } else { next(&mut random) % PAGES };
                    let (at, byte) = (next(&mut random) % PAGE, next(&mut random) as u8);
                    let shows_b = lock(&pages[p]);
                    let address = base + p * PAGE + at;
                    // SAFETY: inside the sections, whose writers hold the lock.
                    unsafe {
                        if *shows_b {
                            core_textures::host_write(address, 1, Some(true));
                            ((other + p * PAGE + at) as *mut u8).write_volatile(byte);
                            core_textures::host_write(address, 1, Some(false));
                        } else if next(&mut random) % 3 == 0 {
                            core_textures::host_write(address, 1, Some(true));
                            (address as *mut u8).write_volatile(byte);
                            core_textures::host_write(address, 1, Some(false));
                        } else {
                            (address as *mut u8).write_volatile(byte);
                        }
                    }
                    drop(shows_b);
                    std::thread::sleep(Duration::from_micros(200));
                }
            });
        }
        let check = || -> Result<usize> {
            let mut random = 0x51_7CC1;
            let mut reads = 0;
            let began = Instant::now();
            while began.elapsed() < Duration::from_secs(12) {
                read_pages(base, 0..PAGES);
                let mut list: Vec<usize> = (0..16).map(|_| next(&mut random) % PAGES).collect();
                list.sort_unstable();
                list.dedup();
                let mut held: Vec<_> = list.iter().map(|&p| lock(&pages[p])).collect();
                match next(&mut random) % 16 {
                    0 => {
                        // The card writes one of them.
                        let p = list[0];
                        used([((base + p * PAGE) as u64, 4096, true)].into_iter());
                        let value = next(&mut random) as u32;
                        // SAFETY: inside the buffer.
                        card.run(|c| unsafe {
                            gpu.device.cmd_fill_buffer(c, buffer.handle, (p * PAGE) as u64, 4096, value);
                        })?;
                        let home = if *held[0] { other } else { base } + p * PAGE;
                        // SAFETY: a mapped page nobody writes now.
                        let got = unsafe { (home as *const u32).read_volatile() };
                        ensure!(got == value, "the card's write to page {p} is not in the title's memory");
                    }
                    1 => {
                        // The title maps the other section's page there.
                        let p = list[0];
                        *held[0] = !*held[0];
                        view_unmapping(base + p * PAGE, PAGE);
                        view_mapped(base + p * PAGE, PAGE, if *held[0] { b.handle } else { a.handle }, (p * PAGE) as u64);
                    }
                    _ => {}
                }
                let got = card.read(&buffer, &list)?;
                for (i, &p) in list.iter().enumerate() {
                    let home = if *held[i] { other } else { base } + p * PAGE;
                    // SAFETY: a mapped page nobody writes now.
                    let is = unsafe { std::slice::from_raw_parts(home as *const u8, PAGE) };
                    ensure!(&got[i * PAGE..(i + 1) * PAGE] == is, "page {p} is stale after {reads} reads (b: {})", *held[i]);
                }
                reads += list.len();
                drop(held);
                next_frame();
            }
            Ok(reads)
        };
        let result = check();
        done.store(true, SeqCst);
        result
    });
    let reads = result?;
    eprintln!(
        "hot stress | reads={reads} moves={} cpu={} host={} remap={} bound={} refused={REFUSED:?}",
        MOVES.load(SeqCst) - moves,
        left(Cause::Cpu) - cpu,
        left(Cause::Host) - host,
        left(Cause::Remap) - remap,
        bound(),
    );
    assert!(MOVES.load(SeqCst) - moves > 200, "hardly anything moved");
    assert!(left(Cause::Cpu) > cpu && left(Cause::Host) > host && left(Cause::Remap) > remap);
    assert_eq!((UNSEEN_CPU.load(SeqCst), UNSEEN_CARD.load(SeqCst)), (bad_cpu, bad_card), "writes nobody told of");

    TEST_SWITCH.store(1, SeqCst);
    for _ in 0..6 {
        step(&gpu);
        card.read(&buffer, &[0])?;
    }
    assert_eq!(OURS_ALL.load(SeqCst), 0);
    view_unmapping(base, PAGES * PAGE);
    freeing(base, 0);
    super::super::flush_binds(&gpu);
    clear(&gpu);
    card.close();
    drop(buffer);
    clear_test_device_caches();
    FORCE.with(|f| f.set(false));
    Ok(())
}

/// `HOT_BESIDE_TEXTURES`: geometry and watched textures in the same pages, some
/// with common 4 KiB, some over two pages, all written by the CPU and the host
/// while the card reads. The card never reads an old byte, and a texture that
/// says it is clean has the bytes of its last detile.
#[test]
fn gpu_hot_pages_beside_textures() -> Result<()> {
    use crate::live;
    const PART: usize = 4096;
    const GROUP: usize = 4;
    const PAGES: usize = 48;
    let _serial = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
    // It changes how all watches of the process share their pages.
    let _alone = core_textures::tests::ALONE.lock().unwrap_or_else(|p| p.into_inner());
    FORCE.with(|f| f.set(true));
    let gpu = Gpu::open()?;
    ensure!(gpu.sparse_binding, "device has no sparse binding on the main queue");
    let a = TestSection::new(PAGES * PAGE)?;
    fill(&a, 77);
    let base = a.title().as_ptr() as usize;
    section_opened(a.handle, (PAGES * PAGE) as u64, true);
    reserved(base, PAGES * PAGE);
    view_mapped(base, PAGES * PAGE, a.handle, 0);
    let (buffer, _) = resolve(&gpu, base as u64, (PAGES * PAGE) as u64).context("resolve")?;
    let card = Card::new(&gpu, GROUP * PAGE)?;
    for (id, value) in [(live::Id::HotVramTold, 1), (live::Id::WatchShared, 2), (live::Id::HotBesideTextures, 1), (live::Id::ArmAside, 1)] {
        live::set_for_test(id, value);
    }
    // In 4 KiB from the group's start: page 0 has none, page 1 one inside, page
    // 2 two with a common part, and one lies over pages 2 and 3.
    const PLACES: [std::ops::Range<usize>; 5] = [19..23, 34..38, 37..41, 44..52, 60..62];
    struct Texture {
        at: std::ops::Range<usize>,
        watch: Arc<core_textures::Watch>,
        bytes: Vec<u8>,
    }
    // SAFETY: a mapped range nobody writes while its group is locked.
    let now_there = |at: &std::ops::Range<usize>| unsafe { std::slice::from_raw_parts((base + at.start) as *const u8, at.len()) };
    let make = |group: usize, i: usize| -> Result<Texture> {
        let start = group * GROUP * PAGE;
        let at = start + PLACES[i].start * PART..start + PLACES[i].end * PART;
        let watch = core_textures::watch((base + at.start) as u64, at.len() as u64).context("no watch")?;
        Ok(Texture { at, watch, bytes: Vec::new() })
    };
    let groups: Vec<Mutex<Vec<Texture>>> = (0..PAGES / GROUP)
        .map(|g| Ok(Mutex::new((0..PLACES.len()).map(|i| make(g, i)).collect::<Result<_>>()?)))
        .collect::<Result<_>>()?;
    let next = |state: &mut u64| {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state as usize
    };
    on(1000);
    let done = AtomicBool::new(false);
    let (moves, bad_cpu, bad_card) = (MOVES.load(SeqCst), UNSEEN_CPU.load(SeqCst), UNSEEN_CARD.load(SeqCst));
    let result = std::thread::scope(|scope| -> Result<[usize; 4]> {
        scope.spawn(|| {
            while !done.load(SeqCst) {
                step(&gpu);
                std::thread::yield_now();
            }
        });
        for thread in 0..3u64 {
            let (groups, done, next) = (&groups, &done, &next);
            scope.spawn(move || {
                let mut random = 0xB0B + thread * 7717;
                while !done.load(SeqCst) {
                    // Most groups are left alone long enough to move.
                    let g = if next(&mut random) % 8 != 0 { next(&mut random) % 3 } else { next(&mut random) % groups.len() };
                    let (at, byte) = (next(&mut random) % (GROUP * PAGE), next(&mut random) as u8);
                    let held = lock(&groups[g]);
                    let address = base + g * GROUP * PAGE + at;
                    let told = next(&mut random) % 3 == 0;
                    if told {
                        core_textures::host_write(address, 1, Some(true));
                    }
                    // SAFETY: inside the section, whose writers hold the lock.
                    unsafe { (address as *mut u8).write_volatile(byte) };
                    if told {
                        core_textures::host_write(address, 1, Some(false));
                    }
                    drop(held);
                    std::thread::sleep(Duration::from_micros(300));
                }
            });
        }
        let check = || -> Result<[usize; 4]> {
            let mut random = 0x51_7CC1;
            let (mut reads, mut mixed, mut detiles, mut clean) = (0, 0, 0, 0);
            let began = Instant::now();
            while began.elapsed() < Duration::from_secs(15) {
                read_pages(base, 0..PAGES);
                let g = next(&mut random) % groups.len();
                let mut held = lock(&groups[g]);
                if next(&mut random) % 3 == 0 {
                    // A texture goes and another one comes.
                    let i = next(&mut random) % PLACES.len();
                    held.retain(|t| t.at.start != (g * GROUP * 16 + PLACES[i].start) * PART);
                    held.push(make(g, i)?);
                }
                for texture in held.iter_mut() {
                    if texture.watch.dirty() {
                        // Its new bytes are what the card reads from now on.
                        if next(&mut random) % 2 == 0 {
                            texture.watch.detiled();
                        } else {
                            texture.watch.detiled_aside();
                            core_textures::wait_armed();
                        }
                        texture.bytes.clear();
                        detiles += 1;
                    }
                }
                // Off for a moment now and then: what is still there hears on.
                live::set_for_test(live::Id::HotBesideTextures, i64::from(reads % 4096 >= 64));
                let area = area_at(base).context("no area")?;
                for p in g * GROUP..(g + 1) * GROUP {
                    let page = &area.pages[(base + p * PAGE - area.base) / PAGE];
                    let closed = page.closed.load(SeqCst);
                    mixed += usize::from(page.state.load(SeqCst) & (BOUND | ARMED) == BOUND | ARMED && closed != 0 && closed != u16::MAX);
                }
                let list: Vec<usize> = (g * GROUP..(g + 1) * GROUP).collect();
                let got = card.read(&buffer, &list)?;
                let from = g * GROUP * PAGE;
                ensure!(got[..] == *now_there(&(from..from + GROUP * PAGE)), "group {g} is stale after {reads} reads");
                for texture in held.iter_mut() {
                    let bytes = &got[texture.at.start - from..texture.at.end - from];
                    if texture.bytes.is_empty() {
                        texture.bytes = bytes.to_vec();
                    } else if !texture.watch.dirty() {
                        clean += 1;
                        ensure!(texture.bytes == bytes, "a store into the texture at {:?} of group {g} was seen by nobody", texture.at);
                    }
                }
                reads += 1;
                drop(held);
                next_frame();
            }
            Ok([reads, mixed, detiles, clean])
        };
        let result = check();
        done.store(true, SeqCst);
        result
    });
    let [reads, mixed, detiles, clean] = result?;
    eprintln!(
        "hot beside textures | reads={reads} of pages with both in vram={mixed} detiles={detiles} found_clean={clean} moves={} bound={} waited_for_one_going={} refused={REFUSED:?}",
        MOVES.load(SeqCst) - moves, bound(), core_textures::WAITED_GOING.load(SeqCst),
    );
    assert!(mixed > 200, "pages with both were hardly ever in VRAM");
    assert!(detiles > 100 && clean > 1000);
    assert_eq!((UNSEEN_CPU.load(SeqCst), UNSEEN_CARD.load(SeqCst)), (bad_cpu, bad_card), "writes nobody told of");

    // Off again: they go home by themselves.
    live::set_for_test(live::Id::HotBesideTextures, 0);
    for _ in 0..6 {
        step(&gpu);
        card.read(&buffer, &[0])?;
    }
    assert_eq!(OURS_ALL.load(SeqCst), 0);
    drop(groups);
    assert!((0..PAGES).all(|p| is_writable(base + p * PAGE)), "pages stay read-only");
    TEST_SWITCH.store(1, SeqCst);
    step(&gpu);
    for id in [live::Id::HotVramTold, live::Id::WatchShared, live::Id::ArmAside] {
        live::set_for_test(id, 0);
    }
    view_unmapping(base, PAGES * PAGE);
    freeing(base, 0);
    super::super::flush_binds(&gpu);
    clear(&gpu);
    card.close();
    drop(buffer);
    clear_test_device_caches();
    FORCE.with(|f| f.set(false));
    Ok(())
}

/// The title takes a part of a texture's memory away (`unmanaged`), and the rest
/// of it opens. What lies beside that on a page in VRAM is still the title's to
/// write: the page has to hear of it first, or the card reads the old bytes.
#[test]
fn gpu_hot_pages_hear_when_a_texture_loses_memory() -> Result<()> {
    use crate::live;
    const PART: usize = 4096;
    const PAGES: usize = 8;
    let _serial = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
    let _alone = core_textures::tests::ALONE.lock().unwrap_or_else(|p| p.into_inner());
    FORCE.with(|f| f.set(true));
    let gpu = Gpu::open()?;
    ensure!(gpu.sparse_binding, "device has no sparse binding on the main queue");
    let a = TestSection::new(PAGES * PAGE)?;
    fill(&a, 77);
    let base = a.title().as_ptr() as usize;
    section_opened(a.handle, (PAGES * PAGE) as u64, true);
    reserved(base, PAGES * PAGE);
    view_mapped(base, PAGES * PAGE, a.handle, 0);
    let (buffer, _) = resolve(&gpu, base as u64, (PAGES * PAGE) as u64).context("resolve")?;
    let card = Card::new(&gpu, PAGE)?;
    for (id, value) in [(live::Id::HotVramTold, 1), (live::Id::WatchShared, 2), (live::Id::HotBesideTextures, 1), (live::Id::ArmAside, 1)] {
        live::set_for_test(id, value);
    }
    // Four parts at the end of page 2 and four at the start of page 3.
    let page = base + 2 * PAGE;
    let at = base + 44 * PART;
    let watch = core_textures::watch(at as u64, (8 * PART) as u64).context("no watch")?;
    watch.detiled();
    core_textures::wait_armed();
    on(1000);
    let mut frames = 0;
    while !is_bound(page) && frames < 4000 {
        read_pages(base, 0..PAGES);
        step(&gpu);
        card.read(&buffer, &[2])?;
        next_frame();
        frames += 1;
    }
    ensure!(is_bound(page), "the page with a part of the texture never moved");
    ensure!(!watch.dirty(), "nobody wrote yet");
    let unseen = UNSEEN_CPU.load(SeqCst);
    core_textures::unmanaged(base + 3 * PAGE, PAGE);
    // SAFETY: the test's own memory, in the rest of the texture.
    unsafe {
        let byte = (at + 100) as *mut u8;
        byte.write_volatile(!byte.read_volatile());
    }
    // At once: the check that goes round all pages would find it in the end.
    let got = card.read(&buffer, &[2])?;
    // SAFETY: as above, nobody writes now.
    let there = unsafe { std::slice::from_raw_parts(page as *const u8, PAGE) };
    let old = got.iter().zip(there).filter(|(card, now)| card != now).count();
    let was_bound = is_bound(page);
    for _ in 0..8 {
        step(&gpu);
        card.read(&buffer, &[2])?;
        next_frame();
    }
    let unseen = UNSEEN_CPU.load(SeqCst) - unseen;

    drop(watch);
    live::set_for_test(live::Id::HotBesideTextures, 0);
    TEST_SWITCH.store(1, SeqCst);
    for _ in 0..6 {
        step(&gpu);
        card.read(&buffer, &[0])?;
    }
    for id in [live::Id::HotVramTold, live::Id::WatchShared, live::Id::ArmAside] {
        live::set_for_test(id, 0);
    }
    view_unmapping(base, PAGES * PAGE);
    freeing(base, 0);
    super::super::flush_binds(&gpu);
    clear(&gpu);
    card.close();
    drop(buffer);
    clear_test_device_caches();
    FORCE.with(|f| f.set(false));
    ensure!(old == 0, "the card reads {old} old bytes (page in VRAM after {frames} frames, still there: {was_bound}, writes the check found: {unseen})");
    ensure!(unseen == 0, "{unseen} writes nobody told of");
    Ok(())
}

/// The watch over copied bytes has a page read-only when it moves, and opens
/// it itself at the first write; or it closes one that has moved. Told
/// (`HOT_VRAM_TOLD`), the page goes home first, both ways round. Needs
/// `OLDWOLF_COPY_BACKING=1`, as the game is started.
#[test]
fn gpu_hot_pages_hear_of_the_copy_watch() -> Result<()> {
    use crate::{copy_backing::write_watch, live};
    use victory_hle::oldwolf_graphics::MemoryEvent;
    if !write_watch::enabled() {
        eprintln!("hot copy watch | not run: OLDWOLF_COPY_BACKING=1 is not set");
        return Ok(());
    }
    let _serial = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
    FORCE.with(|f| f.set(true));
    let gpu = Gpu::open()?;
    ensure!(gpu.sparse_binding, "device has no sparse binding on the main queue");
    const PAGES: usize = 16;
    let a = TestSection::new(PAGES * PAGE)?;
    fill(&a, 613);
    let base = a.title().as_ptr() as usize;
    section_opened(a.handle, (PAGES * PAGE) as u64, true);
    reserved(base, PAGES * PAGE);
    view_mapped(base, PAGES * PAGE, a.handle, 0);
    write_watch::event(MemoryEvent::ViewMapped { address: base, size: PAGES * PAGE, section: a.handle, offset: 0 });
    let (buffer, _) = resolve(&gpu, base as u64, (PAGES * PAGE) as u64).context("resolve")?;
    let card = Card::new(&gpu, PAGE)?;
    let page = |p: usize| p * PAGE..(p + 1) * PAGE;

    live::set_for_test(live::Id::HotVramTold, 1);
    // Our fault handler first, so that the watch's comes in front of it: the
    // way round in which nothing was heard.
    core_textures::settled(|_| ());
    let watched = write_watch::RangeStamp::capture((base + 2 * PAGE) as u64, PAGE as u64).context("no watch")?;
    assert!(!is_writable(base + 2 * PAGE));
    on(1000);
    let round = |n: usize| -> Result<()> {
        for _ in 0..n {
            read_pages(base, 0..PAGES);
            step(&gpu);
            card.read(&buffer, &[0])?;
            step(&gpu);
            next_frame();
        }
        Ok(())
    };
    round(40)?;
    assert!(is_bound(base + 2 * PAGE) && is_bound(base + 4 * PAGE), "refused {REFUSED:?}");

    let (cpu, unseen) = (left(Cause::Cpu), UNSEEN_CPU.load(SeqCst));
    a.title()[2 * PAGE + 5] ^= 0xFF;
    assert_eq!(left(Cause::Cpu), cpu + 1, "the write was not heard of");
    assert!(card.read(&buffer, &[2])? == a.title()[page(2)], "the card reads the old copy");

    let later = write_watch::RangeStamp::capture((base + 4 * PAGE) as u64, PAGE as u64).context("no watch")?;
    assert!(!is_bound(base + 4 * PAGE), "still held under the new watch");
    a.title()[4 * PAGE + 9] ^= 0xFF;
    assert!(card.read(&buffer, &[4])? == a.title()[page(4)], "the card reads the old copy");
    round(40)?;
    assert_eq!(UNSEEN_CPU.load(SeqCst), unseen);
    assert!(!BROKEN.load(SeqCst));
    drop((watched, later));

    live::set_for_test(live::Id::HotVramTold, 0);
    TEST_SWITCH.store(1, SeqCst);
    for _ in 0..6 {
        step(&gpu);
        card.read(&buffer, &[0])?;
    }
    write_watch::event(MemoryEvent::ViewUnmapping { address: base, size: PAGES * PAGE });
    view_unmapping(base, PAGES * PAGE);
    freeing(base, 0);
    super::super::flush_binds(&gpu);
    clear(&gpu);
    card.close();
    drop(buffer);
    clear_test_device_caches();
    FORCE.with(|f| f.set(false));
    Ok(())
}

/// An address finds its region, however many there are and however they lie.
/// No card: these addresses are nobody's.
#[test]
fn hot_an_address_finds_its_area() {
    let _serial = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
    const CHUNK: usize = 1 << CHUNK_SHIFT;
    let base = 0x30_0000_0000;
    // Small ones side by side in one chunk, one over many chunks, one that
    // begins in the middle of a chunk, and one past what the chunks reach.
    let mut spans: Vec<(usize, usize)> = (0..80).map(|i| (base + i * 2 * PAGE, base + (i * 2 + 1) * PAGE)).collect();
    spans.push((base + 16 * CHUNK, base + 40 * CHUNK));
    spans.push((base + 40 * CHUNK + 3 * PAGE, base + 41 * CHUNK));
    spans.push((CHUNKS * CHUNK + 5 * PAGE, CHUNKS * CHUNK + 9 * PAGE));
    let numbers: Vec<u32> = spans.iter().map(|&(a, b)| open(a, b).expect("a place")).collect();
    let is = |address: usize| area_at(address).map(|a| a.number);
    for (&(a, b), &n) in spans.iter().zip(&numbers) {
        assert_eq!((is(a), is(b - 1)), (Some(n), Some(n)), "{a:#x}..{b:#x}");
        assert_ne!(is(b), Some(n));
        assert_eq!(areas_in(a, b).map(|a| a.number).collect::<Vec<_>>(), [n]);
    }
    assert_eq!(is(base + PAGE), None);
    assert_eq!(is(base + 8 * CHUNK), None);
    assert_eq!(areas_in(base + 8 * CHUNK, base + 9 * CHUNK).count(), 0);
    assert_eq!(areas_in(base, base + CHUNK).count(), CHUNK / PAGE / 2);
    assert_eq!(areas_in(base + 39 * CHUNK, base + 41 * CHUNK).count(), 2);
    assert_eq!(areas_in(0, usize::MAX).filter(|a| numbers.contains(&a.number)).count(), spans.len());
    for &n in &numbers {
        close(n);
    }
    for &(a, b) in &spans {
        assert_eq!((is(a), is(b - 1)), (None, None));
        assert_eq!(areas_in(a, b).count(), 0);
    }
    // The places are used again.
    let again = open(base + 16 * CHUNK, base + 17 * CHUNK).expect("a place");
    assert_eq!(is(base + 16 * CHUNK), Some(again));
    assert_eq!(is(base + 17 * CHUNK), None);
    close(again);
}

#[test]
fn hot_a_pool_is_marked_once_a_period() {
    let _serial = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
    lock(&POOLS).clear();
    assert!(first_read(0x1000, 20 << 20, 7));
    assert!(!first_read(0x1000, 20 << 20, 7));
    assert!(first_read(0x1000, 24 << 20, 7), "another range from the same address");
    assert!(first_read(0x1000, 20 << 20, 8));
    // Full: the ones of old periods make room.
    for i in 0..62 {
        assert!(first_read(0x10_0000 + i, 20 << 20, 8));
    }
    assert!(!first_read(0x20_0000, 20 << 20, 8));
    assert!(first_read(0x20_0000, 20 << 20, 20));
    lock(&POOLS).clear();
}

/// `HOT_VRAM_BIG`: a pool of 20 MiB read through one range moves as a whole,
/// a write into it brings one page home, and switched off all of it goes.
#[test]
fn gpu_hot_pages_a_big_pool_moves() -> Result<()> {
    let _serial = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
    FORCE.with(|f| f.set(true));
    let gpu = Gpu::open()?;
    ensure!(gpu.sparse_binding, "device has no sparse binding on the main queue");
    const PAGES: usize = 320;
    let a = TestSection::new(PAGES * PAGE)?;
    fill(&a, 1031);
    let base = a.title().as_ptr() as usize;
    section_opened(a.handle, (PAGES * PAGE) as u64, true);
    reserved(base, PAGES * PAGE);
    view_mapped(base, PAGES * PAGE, a.handle, 0);
    let (buffer, _) = resolve(&gpu, base as u64, (PAGES * PAGE) as u64).context("resolve")?;
    let card = Card::new(&gpu, PAGES * PAGE)?;
    let all: Vec<usize> = (0..PAGES).collect();
    on(1000);
    let round = |n: usize| -> Result<()> {
        for _ in 0..n {
            for _ in 0..3 {
                used([(base as u64, (PAGES * PAGE) as u64, false)].into_iter());
            }
            step(&gpu);
            card.read(&buffer, &[0])?;
            step(&gpu);
            next_frame();
        }
        Ok(())
    };
    TEST_POOLS.store(1, SeqCst);
    round(40)?;
    assert_eq!(bound(), 0, "followed with the switch off");
    TEST_POOLS.store(2, SeqCst);
    round(60)?;
    assert_eq!(bound(), PAGES, "refused {REFUSED:?}");
    assert!(card.read(&buffer, &all)? == a.title(), "the copy is not what the title has");
    a.title()[100 * PAGE + 11] ^= 0xFF;
    assert!(card.read(&buffer, &all)? == a.title(), "stale after a write");
    assert!(!is_bound(base + 100 * PAGE) && is_bound(base + 101 * PAGE));
    TEST_POOLS.store(1, SeqCst);
    round(8)?;
    assert_eq!(bound(), 0, "stays with the switch off");
    assert!((0..PAGES).all(|p| is_writable(base + p * PAGE)));
    assert!(card.read(&buffer, &all)? == a.title());
    assert!(!BROKEN.load(SeqCst));

    TEST_SWITCH.store(1, SeqCst);
    for _ in 0..6 {
        step(&gpu);
        card.read(&buffer, &[0])?;
    }
    view_unmapping(base, PAGES * PAGE);
    freeing(base, 0);
    super::super::flush_binds(&gpu);
    clear(&gpu);
    card.close();
    drop(buffer);
    clear_test_device_caches();
    FORCE.with(|f| f.set(false));
    Ok(())
}

/// What it is for: the same addresses, read before and after.
#[test]
fn gpu_hot_pages_speed() -> Result<()> {
    let _serial = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
    FORCE.with(|f| f.set(true));
    let gpu = Gpu::open()?;
    ensure!(gpu.sparse_binding, "device has no sparse binding on the main queue");
    const PAGES: usize = 768;
    let a = TestSection::new(PAGES * PAGE)?;
    fill(&a, 97);
    let base = a.title().as_ptr() as usize;
    section_opened(a.handle, (PAGES * PAGE) as u64, true);
    reserved(base, PAGES * PAGE);
    view_mapped(base, PAGES * PAGE, a.handle, 0);
    let (buffer, _) = resolve(&gpu, base as u64, (PAGES * PAGE) as u64).context("resolve")?;
    let card = Card::new(&gpu, PAGE)?;
    // SAFETY: a query on a live buffer.
    let types = unsafe { gpu.device.get_buffer_memory_requirements(buffer.handle) }.memory_type_bits;
    let sink = Buffer::block(&gpu, (PAGES * PAGE) as u64, types)?;
    let time = || -> Result<f64> {
        let mut best = f64::MAX;
        for _ in 0..8 {
            let began = Instant::now();
            let part = [vk::BufferCopy { src_offset: 0, dst_offset: 0, size: (PAGES * PAGE) as u64 }];
            // SAFETY: both buffers live through the wait.
            card.run(|c| unsafe { gpu.device.cmd_copy_buffer(c, buffer.handle, sink.handle, &part) })?;
            best = best.min(began.elapsed().as_secs_f64() * 1000.0);
        }
        Ok(best)
    };
    let before = time()?;
    on(1000);
    for _ in 0..60 {
        read_pages(base, 0..PAGES);
        step(&gpu);
        card.read(&buffer, &[0])?;
        step(&gpu);
        next_frame();
    }
    assert_eq!(bound(), PAGES, "refused {REFUSED:?}");
    let after = time()?;
    eprintln!("hot speed | {} MiB: {before:.2} ms from system RAM, {after:.2} ms from VRAM", PAGES * PAGE >> 20);
    let began = Instant::now();
    for _ in 0..100 {
        read_pages(base, 0..PAGES);
        next_frame();
    }
    eprintln!("hot speed | telling of {PAGES} reads: {:.1} us", began.elapsed().as_secs_f64() * 1e4);
    TEST_SWITCH.store(1, SeqCst);
    for _ in 0..6 {
        step(&gpu);
        card.read(&buffer, &[0])?;
    }
    view_unmapping(base, PAGES * PAGE);
    freeing(base, 0);
    super::super::flush_binds(&gpu);
    clear(&gpu);
    card.close();
    drop((buffer, sink));
    clear_test_device_caches();
    FORCE.with(|f| f.set(false));
    assert!(after < before, "no faster in VRAM");
    Ok(())
}

/// A second real view of a section, known to the core like the first.
pub(super) struct Second {
    pub(super) base: usize,
    bytes: usize,
}

impl Second {
    pub(super) fn new(section: &TestSection, bytes: usize) -> Result<Second> {
        use windows_sys::Win32::System::Memory::{FILE_MAP_WRITE, MapViewOfFile};
        // SAFETY: one more view of a live section.
        let view = unsafe { MapViewOfFile(section.handle as _, FILE_MAP_WRITE, 0, 0, bytes) };
        ensure!(!view.Value.is_null(), "second view");
        let base = view.Value as usize;
        reserved(base, bytes);
        view_mapped(base, bytes, section.handle, 0);
        Ok(Second { base, bytes })
    }

    pub(super) fn page(&self, p: usize) -> &mut [u8] {
        // SAFETY: inside the view.
        unsafe { std::slice::from_raw_parts_mut((self.base + p * PAGE) as *mut u8, PAGE) }
    }

    pub(super) fn close(self) {
        use windows_sys::Win32::System::Memory::{MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile};
        view_unmapping(self.base, self.bytes);
        freeing(self.base, 0);
        // SAFETY: our own view.
        unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: self.base as *mut _ }) };
    }
}

fn all_home(gpu: &Arc<Gpu>, card: &Card, buffer: &Buffer) -> Result<()> {
    TEST_SWITCH.store(1, SeqCst);
    for _ in 0..6 {
        step(gpu);
        card.read(buffer, &[0])?;
    }
    step(gpu);
    assert_eq!((bound(), OURS_ALL.load(SeqCst)), (0, 0));
    Ok(())
}

/// The title shows the same memory at two addresses and writes either.
#[test]
fn gpu_hot_pages_two_addresses() -> Result<()> {
    let _serial = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
    FORCE.with(|f| f.set(true));
    let gpu = Gpu::open()?;
    ensure!(gpu.sparse_binding, "device has no sparse binding on the main queue");
    const PAGES: usize = 32;
    let a = TestSection::new(PAGES * PAGE)?;
    fill(&a, 7919);
    let base = a.title().as_ptr() as usize;
    section_opened(a.handle, (PAGES * PAGE) as u64, true);
    reserved(base, PAGES * PAGE);
    view_mapped(base, PAGES * PAGE, a.handle, 0);
    let second = Second::new(&a, PAGES * PAGE)?;
    let other = second.base;
    let (one, _) = resolve(&gpu, base as u64, (PAGES * PAGE) as u64).context("resolve")?;
    let (two, _) = resolve(&gpu, other as u64, (PAGES * PAGE) as u64).context("resolve")?;
    let card = Card::new(&gpu, PAGES * PAGE)?;
    let all: Vec<usize> = (0..PAGES).collect();
    let bad = (UNSEEN_CPU.load(SeqCst), UNSEEN_CARD.load(SeqCst));
    on(1000);
    // Pages 0..24 are read through both, the rest through the first alone.
    let round = |n: usize| -> Result<()> {
        for _ in 0..n {
            read_pages(base, 0..PAGES);
            read_pages(other, 0..24);
            step(&gpu);
            card.read(&one, &[0])?;
            step(&gpu);
            next_frame();
        }
        Ok(())
    };
    let same = |p: usize, what: &str| -> Result<()> {
        let title = &a.title()[p * PAGE..(p + 1) * PAGE];
        ensure!(card.read(&one, &[p])? == title, "{what}: page {p} at the first address");
        ensure!(card.read(&two, &[p])? == title, "{what}: page {p} at the second address");
        Ok(())
    };
    round(60)?;
    assert_eq!(bound(), PAGES, "refused {REFUSED:?}");
    for p in 0..PAGES {
        assert!(is_bound(base + p * PAGE) || is_bound(other + p * PAGE));
        assert_eq!(is_bound(base + p * PAGE) && is_bound(other + p * PAGE), p < 24, "page {p}");
        assert!(!is_writable(base + p * PAGE) && !is_writable(other + p * PAGE), "page {p} is open");
    }
    assert!(card.read(&one, &all)? == a.title() && card.read(&two, &all)? == a.title());

    // The CPU writes through one: both see it, both are open.
    for (p, through) in [(3, second.page(3)), (4, &mut a.title()[4 * PAGE..5 * PAGE]), (28, second.page(28))] {
        through[100] ^= 0xFF;
        assert!(is_writable(base + p * PAGE) && is_writable(other + p * PAGE), "page {p} stays closed");
        same(p, "a write of the CPU")?;
    }
    // The kernel's notice for one opens both.
    core_textures::host_write(other + 5 * PAGE, 100, Some(true));
    second.page(5)[7] ^= 0xFF;
    a.title()[5 * PAGE + 8] ^= 0xFF;
    round(20)?;
    assert!(!is_bound(base + 5 * PAGE), "moved under a write through the other address");
    core_textures::host_write(other + 5 * PAGE, 100, Some(false));
    same(5, "a write of the kernel")?;
    // The card writes through either.
    for (p, buffer, address) in [(6, &one, base), (7, &two, other), (29, &two, other)] {
        assert!(is_bound(base + p * PAGE) || is_bound(other + p * PAGE));
        used([((address + p * PAGE) as u64, 256, true)].into_iter());
        // SAFETY: inside the buffer.
        card.run(|c| unsafe { gpu.device.cmd_fill_buffer(c, buffer.handle, (p * PAGE) as u64, 256, 0x5C5C_5C5C) })?;
        assert!(second.page(p)[..256].iter().all(|&b| b == 0x5C), "page {p} written into the copy");
        same(p, "a write of the card")?;
        round(40)?;
        assert!(!is_bound(base + p * PAGE), "page {p} moved again too soon after a write of the card");
    }
    // The title itself made the second one read-only: it stays so.
    let at = other + 9 * PAGE;
    assert!(protect(at, PAGE_READONLY).is_some());
    core_textures::unmanaged(at, PAGE);
    same(9, "protection")?;
    round(60)?;
    assert!(is_bound(base + 9 * PAGE), "refused {REFUSED:?}");
    a.title()[9 * PAGE] ^= 0xFF;
    assert!(is_writable(base + 9 * PAGE) && !is_writable(at), "the title's own protection is gone");
    same(9, "a read-only address")?;
    // The second address goes, and shows something else.
    assert!(is_bound(base + 10 * PAGE));
    view_unmapping(other + 10 * PAGE, PAGE);
    view_mapped(other + 10 * PAGE, PAGE, a.handle, 11 * PAGE as u64);
    assert!(card.read(&one, &[10])? == a.title()[10 * PAGE..11 * PAGE]);
    assert!(card.read(&two, &[10])? == a.title()[11 * PAGE..12 * PAGE]);
    round(60)?;
    assert!(is_bound(base + 10 * PAGE) && is_bound(base + 11 * PAGE), "refused {REFUSED:?}");
    a.title()[11 * PAGE + 5] ^= 0xFF;
    assert!(card.read(&two, &[10, 11])? == [&a.title()[11 * PAGE..12 * PAGE]; 2].concat());

    assert_eq!((UNSEEN_CPU.load(SeqCst), UNSEEN_CARD.load(SeqCst)), bad, "writes nobody told of");
    all_home(&gpu, &card, &one)?;
    for p in (0..PAGES).filter(|&p| p != 9) {
        assert!(is_writable(base + p * PAGE) && is_writable(other + p * PAGE), "page {p} stays read-only");
    }
    assert!(card.read(&one, &all)? == a.title());
    second.close();
    view_unmapping(base, PAGES * PAGE);
    freeing(base, 0);
    super::super::flush_binds(&gpu);
    clear(&gpu);
    card.close();
    drop((one, two));
    clear_test_device_caches();
    FORCE.with(|f| f.set(false));
    Ok(())
}

/// Threads and the card write through either of two addresses at random.
#[test]
fn gpu_hot_pages_two_addresses_stress() -> Result<()> {
    let _serial = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
    FORCE.with(|f| f.set(true));
    let gpu = Gpu::open()?;
    ensure!(gpu.sparse_binding, "device has no sparse binding on the main queue");
    const PAGES: usize = 128;
    let a = TestSection::new(PAGES * PAGE)?;
    fill(&a, 31);
    let base = a.title().as_ptr() as usize;
    section_opened(a.handle, (PAGES * PAGE) as u64, true);
    reserved(base, PAGES * PAGE);
    view_mapped(base, PAGES * PAGE, a.handle, 0);
    let second = Second::new(&a, PAGES * PAGE)?;
    let bases = [base, second.base];
    let one = resolve(&gpu, bases[0] as u64, (PAGES * PAGE) as u64).context("resolve")?.0;
    let two = resolve(&gpu, bases[1] as u64, (PAGES * PAGE) as u64).context("resolve")?.0;
    let buffers = [&*one, &*two];
    let card = Card::new(&gpu, 16 * PAGE)?;
    let pages: Vec<Mutex<()>> = (0..PAGES).map(|_| Mutex::new(())).collect();
    let done = AtomicBool::new(false);
    let next = |state: &mut u64| {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        (*state >> 8) as usize
    };
    on(1000);
    let moves = MOVES.load(SeqCst);
    let bad = (UNSEEN_CPU.load(SeqCst), UNSEEN_CARD.load(SeqCst));
    let result = std::thread::scope(|scope| -> Result<usize> {
        scope.spawn(|| {
            while !done.load(SeqCst) {
                step(&gpu);
                std::thread::yield_now();
            }
        });
        for thread in 0..3u64 {
            let (pages, done, next) = (&pages, &done, &next);
            scope.spawn(move || {
                let mut random = 0x9E37 + thread * 7717;
                while !done.load(SeqCst) {
                    let p = if next(&mut random) % 8 != 0 { next(&mut random) % 16 } else { next(&mut random) % PAGES };
                    let address = bases[next(&mut random) % 2] + p * PAGE + next(&mut random) % PAGE;
                    let (byte, told) = (next(&mut random) as u8, next(&mut random) % 3 == 0);
                    let held = lock(&pages[p]);
                    if told {
                        core_textures::host_write(address, 1, Some(true));
                    }
                    // SAFETY: inside the section, whose writers hold the lock.
                    unsafe { (address as *mut u8).write_volatile(byte) };
                    if told {
                        core_textures::host_write(address, 1, Some(false));
                    }
                    drop(held);
                    std::thread::sleep(Duration::from_micros(200));
                }
            });
        }
        let check = || -> Result<usize> {
            let mut random = 0x51_7CC1;
            let mut reads = 0;
            let began = Instant::now();
            while began.elapsed() < Duration::from_secs(12) {
                read_pages(bases[0], 0..PAGES);
                read_pages(bases[1], 0..PAGES / 2);
                let mut list: Vec<usize> = (0..16).map(|_| next(&mut random) % PAGES).collect();
                list.sort_unstable();
                list.dedup();
                let held: Vec<_> = list.iter().map(|&p| lock(&pages[p])).collect();
                if next(&mut random) % 16 == 0 {
                    let (p, side) = (list[0], next(&mut random) % 2);
                    used([((bases[side] + p * PAGE) as u64, 4096, true)].into_iter());
                    let value = next(&mut random) as u32;
                    // SAFETY: inside the buffer.
                    card.run(|c| unsafe {
                        gpu.device.cmd_fill_buffer(c, buffers[side].handle, (p * PAGE) as u64, 4096, value);
                    })?;
                    // SAFETY: a mapped page nobody writes now.
                    let got = unsafe { ((base + p * PAGE) as *const u32).read_volatile() };
                    ensure!(got == value, "the card's write to page {p} is not in the title's memory");
                }
                for side in 0..2 {
                    let got = card.read(buffers[side], &list)?;
                    for (i, &p) in list.iter().enumerate() {
                        let is = &a.title()[p * PAGE..(p + 1) * PAGE];
                        ensure!(&got[i * PAGE..(i + 1) * PAGE] == is, "page {p} is stale at address {side} after {reads} reads");
                    }
                }
                reads += list.len();
                drop(held);
                next_frame();
            }
            Ok(reads)
        };
        let result = check();
        done.store(true, SeqCst);
        result
    });
    let reads = result?;
    let moves = MOVES.load(SeqCst) - moves;
    eprintln!("hot two addresses stress | reads={reads} moves={moves} bound={} refused={REFUSED:?}", bound());
    assert!(moves > 200, "hardly anything moved");
    assert_eq!((UNSEEN_CPU.load(SeqCst), UNSEEN_CARD.load(SeqCst)), bad, "writes nobody told of");
    all_home(&gpu, &card, &one)?;
    second.close();
    view_unmapping(base, PAGES * PAGE);
    freeing(base, 0);
    super::super::flush_binds(&gpu);
    clear(&gpu);
    card.close();
    drop((one, two));
    clear_test_device_caches();
    FORCE.with(|f| f.set(false));
    Ok(())
}

/// Full: what nobody reads goes. Short of VRAM: the least read block goes.
/// A write of the card nobody told of: all of it goes, for good.
#[test]
fn gpu_hot_pages_full_short_and_broken() -> Result<()> {
    let _serial = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
    FORCE.with(|f| f.set(true));
    let gpu = Gpu::open()?;
    ensure!(gpu.sparse_binding, "device has no sparse binding on the main queue");
    const PAGES: usize = 2 * BLOCK_PAGES;
    let a = TestSection::new(PAGES * PAGE)?;
    fill(&a, 97);
    let base = a.title().as_ptr() as usize;
    section_opened(a.handle, (PAGES * PAGE) as u64, true);
    reserved(base, PAGES * PAGE);
    view_mapped(base, PAGES * PAGE, a.handle, 0);
    let (buffer, _) = resolve(&gpu, base as u64, (PAGES * PAGE) as u64).context("resolve")?;
    let card = Card::new(&gpu, PAGE)?;
    let same = |p: usize| -> Result<bool> { Ok(card.read(&buffer, &[p])? == a.title()[p * PAGE..(p + 1) * PAGE]) };
    on(1000);
    let round = |n: usize, pages: std::ops::Range<usize>| -> Result<()> {
        for _ in 0..n {
            read_pages(base, pages.clone());
            step(&gpu);
            card.read(&buffer, &[0])?;
            step(&gpu);
            next_frame();
        }
        Ok(())
    };
    let room = |mib: u64| {
        TEST_ROOM.store(mib << 20, SeqCst);
        std::thread::sleep(Duration::from_millis(520));
    };
    // Room for one block.
    room(4096);
    round(60, 0..BLOCK_PAGES)?;
    assert_eq!(bound(), BLOCK_PAGES, "refused {REFUSED:?}");
    room((KEEP >> 20) + 1);
    let cold = left(Cause::Cold);
    round(60, BLOCK_PAGES..PAGES)?;
    assert_eq!(left(Cause::Cold), cold, "went before they were cold");
    round(300, BLOCK_PAGES..PAGES)?;
    assert!(left(Cause::Cold) > cold, "full, and nothing went");
    assert!(is_bound(base + BLOCK_PAGES * PAGE), "nothing took the place");
    assert!(same(3)? && same(BLOCK_PAGES + 3)?);

    // Two blocks; the first half is read, so the other one goes.
    room(4096);
    round(200, 0..PAGES)?;
    assert_eq!(bound(), PAGES, "refused {REFUSED:?}");
    let block_of = |p: usize| {
        let hot = lock(&HOT);
        hot.slots.iter().position(|m| m.as_ref().is_some_and(|m| m.start() == base + p * PAGE)).map(|s| s / BLOCK_PAGES)
    };
    let kept: Vec<usize> = (0..PAGES).filter(|&p| block_of(p) == Some(1)).collect();
    assert_eq!(kept.len(), BLOCK_PAGES);
    let some = |n: usize| -> Result<()> {
        for _ in 0..n {
            used(kept.iter().map(|p| ((base + p * PAGE) as u64, 4096, false)));
            step(&gpu);
            card.read(&buffer, &[0])?;
            step(&gpu);
            next_frame();
        }
        Ok(())
    };
    some(40)?;
    room(1);
    some(2)?;
    TEST_ROOM.store((KEEP >> 20) + 1 << 20, SeqCst);
    some(10)?;
    assert_eq!(bound(), BLOCK_PAGES, "one block goes");
    assert!(kept.iter().all(|p| is_bound(base + p * PAGE)), "the block that is read went");
    assert_eq!(lock(&HOT).blocks.iter().flatten().count(), 1, "the memory was not given back");
    assert!(same(kept[0])? && same(3)?);

    // Nobody tells of this one: it lands in the copy, and that is seen.
    let bad = UNSEEN_CARD.load(SeqCst);
    for &p in kept.iter().take(512) {
        // SAFETY: inside the buffer.
        card.run(|c| unsafe { gpu.device.cmd_fill_buffer(c, buffer.handle, (p * PAGE) as u64, 256, 0x5C5C_5C5C) })?;
    }
    let began = Instant::now();
    while !BROKEN.load(SeqCst) && began.elapsed() < Duration::from_secs(20) {
        // A copy back goes with the next pages that move, or alone.
        some(1)?;
    }
    assert!(BROKEN.load(SeqCst) && UNSEEN_CARD.load(SeqCst) > bad, "not seen");
    some(40)?;
    assert_eq!((bound(), OURS_ALL.load(SeqCst)), (0, 0), "moves again after that");
    assert!(lock(&HOT).blocks.iter().all(Option::is_none), "blocks stay");
    assert!(same(kept[0])?);
    view_unmapping(base, PAGES * PAGE);
    freeing(base, 0);
    super::super::flush_binds(&gpu);
    clear(&gpu);
    card.close();
    drop(buffer);
    clear_test_device_caches();
    FORCE.with(|f| f.set(false));
    Ok(())
}

/// Exercises `wait_state` + `wake_state` across concurrent waiters and wakers
/// with a 2000 ms WaitOnAddress timeout, yielding coordination loops, at most
/// 2 waiter threads, and hard 3 s deadlines on every loop.
#[test]
fn wait_state_never_loses_wakeup_across_concurrent_transitions() {
    const ROUNDS: u32 = 400;
    const WAITERS: usize = 2;
    let state = AtomicU16::new(0);
    let entered = [const { AtomicU32::new(0) }; WAITERS];
    let round_seen = [const { AtomicU32::new(0) }; WAITERS];
    let started = Instant::now();
    let deadline = started + Duration::from_secs(3);
    std::thread::scope(|scope| {
        for id in 0..WAITERS {
            let state = &state;
            let entered = &entered[id];
            let seen = &round_seen[id];
            scope.spawn(move || {
                for r in 1..=ROUNDS {
                    loop {
                        assert!(Instant::now() < deadline, "waiter {id} timed out waiting for round {r} arm");
                        let s = state.load(SeqCst);
                        if s == u16::MAX {
                            return;
                        }
                        if s & (OWN | OPENING | GUARDING) != 0 && seen.load(SeqCst) < r {
                            // Signal waker that this waiter observed round `r` and is entering wait_state.
                            entered.store(r, SeqCst);
                            break;
                        }
                        std::thread::yield_now();
                    }
                    loop {
                        assert!(Instant::now() < deadline, "waiter {id} timed out waiting for round {r} clear");
                        let s = state.load(SeqCst);
                        if s & (OWN | OPENING | GUARDING) == 0 {
                            break;
                        }
                        wait_state(state, s, 0, 2000);
                    }
                    seen.store(r, SeqCst);
                }
            });
        }
        for r in 1..=ROUNDS {
            let bits = match r % 3 {
                0 => OURS | OWN,
                1 => OURS | OPENING,
                _ => OURS | GUARDING,
            };
            state.store(bits, SeqCst);
            // Wait until every waiter has observed round `r` before clearing;
            // waiters now race directly between `entered.store` and `WaitOnAddress`.
            for slot in &entered {
                while slot.load(SeqCst) < r {
                    assert!(Instant::now() < deadline, "waker timed out waiting for waiters to enter round {r}");
                    std::thread::yield_now();
                }
            }
            if r % 4 == 0 {
                std::thread::yield_now();
            }
            state.fetch_and(!(OWN | OPENING | GUARDING), SeqCst);
            wake_state(&state);
            for slot in &round_seen {
                while slot.load(SeqCst) < r {
                    assert!(Instant::now() < deadline, "waker timed out waiting for waiters to finish round {r}");
                    std::thread::yield_now();
                }
            }
        }
        state.store(u16::MAX, SeqCst);
        wake_state(&state);
    });
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "lost wakeup suspected: {ROUNDS} rounds took {:?}",
        started.elapsed()
    );
}

#[test]
fn page_home_classifies_state_bits_without_gpu() {
    assert_eq!(classify_page_state(0), "sys");
    assert_eq!(classify_page_state(BOUND), "hot");
    assert_eq!(classify_page_state(BOUND | OURS | ARMED), "hot");
    assert_eq!(classify_page_state(BOUND | OWN | OURS), "own");
    assert_eq!(classify_page_state(OURS), "moving");
    assert_eq!(classify_page_state(OWN), "moving");
    assert_eq!(classify_page_state(LEAVING), "moving");
    assert_eq!(classify_page_state(OPENING), "moving");
    assert_eq!(classify_page_state(GUARDING), "moving");
    assert_eq!(page_home(0), "sys");
}

#[test]
fn gpu_writes_keep_own_leaves_card_owned_pages_and_evicts_read_only_copies() {
    let _serial = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
    let base: usize = 0x7d00_0000_0000;
    let size: usize = 2 * PAGE;
    let number = open(base, base + size).expect("open synthetic area");
    let area = area(number as usize).expect("synthetic area");
    let p_own = &area.pages[0];
    let p_ro = &area.pages[1];
    p_own.state.store(OURS | OWN | BOUND, SeqCst);
    p_ro.state.store(OURS | BOUND, SeqCst);
    area.ours.fetch_add(2, SeqCst);
    OURS_ALL.fetch_add(2, SeqCst);
    crate::live::set_for_test(crate::live::Id::GpuWritesKeepOwn, 1);

    let began = Instant::now();
    crate::guest::gpu_writes_queued_from_card(
        [(base as u64, 64u64), ((base + PAGE) as u64, 64u64)].into_iter(),
    );
    assert!(
        began.elapsed() < Duration::from_millis(500),
        "gpu_writes_queued_from_card must not stall in own::touch"
    );
    assert_eq!(
        p_own.state.load(SeqCst),
        OURS | OWN | BOUND,
        "card-owned VRAM page must remain OWN on GPU writes"
    );
    assert_eq!(
        p_own.by.load(Relaxed),
        Cause::Card as u8 + 1,
        "GPU write must record Card cause, not Host"
    );
    assert!(
        p_ro.state.load(SeqCst) & LEAVING != 0,
        "read-only hot copy must still leave VRAM on GPU writes"
    );

    crate::live::set_for_test(crate::live::Id::GpuWritesKeepOwn, 0);
    p_own.state.store(0, SeqCst);
    p_ro.state.store(0, SeqCst);
    RETURNS.store(false, SeqCst);
    area.ours.fetch_sub(2, SeqCst);
    OURS_ALL.fetch_sub(2, SeqCst);
    close(number);
}
