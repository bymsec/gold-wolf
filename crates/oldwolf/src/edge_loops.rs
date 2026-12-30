//! What a pixel shader's "serve the first lane's value, leave, again" loop
//! costs on this card, against the same program without the loop (`flat` in
//! programs.txt), over small triangles, holes, and a loop in a loop.
//! 12-30, RX 580 2048SP, 1280x704, one loop, triangles of 16 pixels: every
//! pixel wants another texture 0.98 -> 0.31 ms, most want the same 0.28 -> 0.27.
//! A brake of 64 turns instead of 1,024 changes nothing: no helper lane stays
//! behind in these loops. Card tests, run by name:
//! `cargo test --profile diag -p oldwolf edge_loop -- --ignored --nocapture`.
//! `OLDWOLF_EDGE_VS=<vs.spv>`: the vertex shader (small triangles over the target).
use ash::vk;
use victory_shader::native::{HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};

use super::lower::{self, BINDING_SAMPLED, BINDING_SAMPLERS, BINDING_USAGE};
use crate::{gpu::Gpu, image::Image, memory::{Buffer, Placement}};

const W: u32 = 1280;
const H: u32 = 704;

const fn vop1(op: u16, vdst: u8, src0: u16) -> u32 {
    0x7E00_0000 | (vdst as u32) << 17 | (op as u32) << 9 | (src0 as u32 & 0x1FF)
}
const fn vop2(op: u8, vdst: u8, src0: u16, vsrc1: u8) -> u32 {
    (op as u32) << 25 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1FF)
}
const fn vgpr(n: u8) -> u16 {
    256 + n as u16
}

/// A console pixel shader with the waterfall loop of the title's glass
/// programs: the texture is picked by bands of 8 pixels whose borders lie
/// inside the 2x2 quads, as the borders of the shadow cascades do.
///
/// `spread`: every pixel of a block of 8x8 wants another of 64 textures.
/// `holes`: three of four pixels are thrown out before the loops, as the
/// broken parts of a pane are. `half`: a program for waves of 32, whose first
/// lane is asked for with a ballot, and a ballot leaves helper lanes out.
/// `nested`: a second loop inside for the sampler, as most of the glass programs have.
fn glass(loops: usize, spread: bool, holes: bool, half: bool, nested: bool) -> NativeProgram {
    let mut w: Vec<u32> = vec![0xBE80_0000 | 5 << 16 | 3 << 8 | 0x80, 0xBE80_0000 | 7 << 16 | 3 << 8 | 0x80];
    w.extend([0x3D << 26 | 0x02 << 18 | 24 << 6 | (6 >> 1), 125 << 25]); // s_load_dwordx4 s[24:27], s[6:7]
    w.push(vop1(0x007, 2, vgpr(0))); // v_cvt_u32_f32 v2, v0
    w.push(vop1(0x007, 3, vgpr(1)));
    let mut out = None;
    if holes {
        // v5 = (x & 1) | (y & 1); exec &= v5 == 0; all gone: to the export
        w.push(vop2(0x1C, 5, vgpr(2), 3)); // v_or_b32 v5, v2, v3
        w.push(vop2(0x1B, 5, 0x81, 5)); // v_and_b32 v5, 1, v5
        w.push(0x7C00_0000 | 0xC2 << 17 | 5 << 9 | 0x80); // v_cmp_eq_u32 vcc, 0, v5
        w.push(0x8000_0000 | (if half { 0x0E } else { 0x0F }) << 23 | 126 << 16 | 106 << 8 | 126); // s_and exec, exec, vcc
        out = Some(w.len());
        w.push(0xBF88_0000); // s_cbranch_execz
    }
    if spread {
        w.push(vop2(0x1B, 2, 0x87, 2)); // v_and_b32 v2, 7, v2
        w.push(vop2(0x1B, 3, 0x87, 3));
        w.push(vop2(0x1A, 3, 0x83, 3)); // v_lshlrev_b32 v3, 3, v3
        w.push(vop2(0x1C, 2, vgpr(2), 3)); // v_or_b32 v2, v2, v3
    } else {
        w.push(vop2(0x25, 2, 0x81, 2)); // v_add_nc_u32 v2, 1, v2
        w.push(vop2(0x16, 2, 0x83, 2)); // v_lshrrev_b32 v2, 3, v2
        w.push(vop2(0x1B, 2, 0x83, 2)); // v_and_b32 v2, 3, v2
    }
    w.push(vop2(0x1A, 4, 0x85, 2)); // v_lshlrev_b32 v4, 5, v2
    w.push(vop2(0x08, 6, 255, 0));
    w.push(0.0625f32.to_bits());
    w.push(vop2(0x08, 7, 255, 1));
    w.push(0.0625f32.to_bits());
    // v5 = ((y >> 1) & 3) << 4: the sampler's place
    w.push(vop1(0x007, 5, vgpr(1)));
    w.push(vop2(0x16, 5, 0x81, 5));
    w.push(vop2(0x1B, 5, 0x83, 5));
    w.push(vop2(0x1A, 5, 0x84, 5));
    for _ in 0..if nested { loops } else { 0 } {
        let two = |op: u32, d: u32, a: u32, b: u32| 0x8000_0000 | op << 23 | d << 16 | b << 8 | a;
        let back = |w: &mut Vec<u32>, start: usize| {
            let delta = (start as isize - (w.len() as isize + 1)) as i16 as u16 as u32;
            w.push(0xBF89_0000 | delta); // s_cbranch_execnz
        };
        w.push(0xBE8E_047E); // s_mov_b64 s[14:15], exec
        let outer = w.len();
        w.push(0x7E14_0504); // v_readfirstlane_b32 s10, v4
        w.extend([0xD4C2_001E, 0x0002_080A]); // v_cmp_eq_u32_e64 s[30:31], s10, v4
        w.push(0xBE8C_241E); // s_and_saveexec_b64 s[12:13], s[30:31]
        w.push(0xBE9E_047E); // s_mov_b64 s[30:31], exec
        let inner = w.len();
        w.push(0x7E16_0505); // v_readfirstlane_b32 s11, v5
        w.extend([0xD4C2_006A, 0x0002_0A0B]); // v_cmp_eq_u32_e64 vcc, s11, v5
        w.push(0xBE9C_246A); // s_and_saveexec_b64 s[28:29], vcc
        w.extend([(0x3Du32 << 26) | (0x03 << 18) | (16 << 6) | (4 / 2), 10u32 << 25]);
        w.extend([(0x3Du32 << 26) | (0x02 << 18) | (24 << 6) | (6 / 2), 11u32 << 25]);
        w.extend([(0x3Cu32 << 26) | (0x20 << 18) | (0xF << 8) | (1 << 3), 6u32 | (8 << 8) | ((16 / 4) << 16) | ((24 / 4) << 21)]);
        w.push(two(0x13, 126, 126, 28)); // s_xor_b64 exec, exec, s[28:29]
        back(&mut w, inner);
        w.push(two(0x15, 126, 12, 30)); // s_andn2_b64 exec, s[12:13], s[30:31]
        back(&mut w, outer);
        w.push(0xBEFE_040E); // s_mov_b64 exec, s[14:15]
        w.push(vop2(0x03, 6, vgpr(8), 6)); // v_add_f32 v6, v8, v6
    }
    for _ in 0..if nested { 0 } else { loops } {
        w.push(if half { 0xBE8E_037E } else { 0xBE8E_047E }); // s_mov s[14:15], exec
        let start = w.len();
        w.push(0x7E14_0504); // v_readfirstlane_b32 s10, v4
        w.extend([0xD4C2_000C, 0x0002_080A]); // v_cmp_eq_u32_e64 s[12:13], s10, v4
        w.push(if half { 0xBE8C_3C0C } else { 0xBE8C_240C }); // s_and_saveexec s[12:13], s[12:13]
        w.extend([(0x3Du32 << 26) | (0x03 << 18) | (16 << 6) | (4 / 2), 10u32 << 25]);
        w.extend([(0x3Cu32 << 26) | (0x20 << 18) | (0xF << 8) | (1 << 3), 6u32 | (8 << 8) | ((16 / 4) << 16) | ((24 / 4) << 21)]);
        w.push(if half { 0x897E_0C7E } else { 0x89FE_0C7E }); // s_xor exec, exec, s[12:13]
        let delta = (start as isize - (w.len() as isize + 1)) as i16 as u16 as u32;
        w.push(0xBF89_0000 | delta); // s_cbranch_execnz
        w.push(if half { 0xBEFE_030E } else { 0xBEFE_040E }); // s_mov exec, s[14:15]
        // The next loop's coordinates come from this one's texture.
        w.push(vop2(0x03, 6, vgpr(8), 6)); // v_add_f32 v6, v8, v6
    }
    if let Some(at) = out {
        w[at] |= (w.len() - at - 1) as u32;
    }
    w.extend([0xF800_180F, 0x0B0A_0908, 0xBF81_0000]);
    let table = |user, slot| RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: user, slot };
    let used = |kind, dwords, user, slot| UsedResource {
        kind, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 0, dwords, user_data: user, slot,
    };
    NativeProgram {
        stage: HwStage::Ps,
        wave64: !half,
        code: w.iter().flat_map(|x| x.to_le_bytes()).collect(),
        vgprs: 16,
        layout: vec![table(4, 0), table(6, 1)],
        used: vec![used(ResourceType::Srv, 8, 4, 0), used(ResourceType::Sampler, 4, 6, 1)],
        io: StageIo::Ps { inputs: Vec::new(), input_addr: 0x100 | 0x200, db_shader_control: 0, patches: Vec::new() },
    }
}

/// The same program with another brake (`WATERFALL_GUARD_TURNS`).
fn braked(words: &[u32], turns: u32) -> Vec<u32> {
    let mut w = words.to_vec();
    let mut at = 5;
    while at < w.len() {
        let n = (w[at] >> 16) as usize;
        if w[at] == (4 << 16 | 43) && w[at + 3] == 1024 {
            w[at + 3] = turns;
        }
        at += n.max(1);
    }
    w
}

fn count(words: &[u32], op: u16) -> usize {
    let (mut at, mut n) = (5, 0);
    while at < words.len() {
        n += usize::from(words[at] as u16 == op);
        at += (words[at] >> 16).max(1) as usize;
    }
    n
}

/// Milliseconds of one draw of small triangles for each form, and whether all
/// forms give one picture.
#[test]
#[ignore]
fn edge_loop_cost() {
    let vs = std::fs::read(std::env::var("OLDWOLF_EDGE_VS").expect("OLDWOLF_EDGE_VS")).unwrap();
    let vs: Vec<u32> = vs.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    let loops = std::env::var("OLDWOLF_EDGE_LOOPS").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    let on = |name| std::env::var(name).is_ok_and(|v| v == "1");
    let native = glass(loops, on("OLDWOLF_EDGE_SPREAD"), on("OLDWOLF_EDGE_HOLES"), on("OLDWOLF_EDGE_HALF"), on("OLDWOLF_EDGE_NESTED"));
    let make = |v2: bool, flat: bool| {
        super::with_v2(v2, || lower::compile_native_with_waterfall(&native, &mut |_| 0, flat)).expect("glass").words
    };
    let mut forms: Vec<(String, Vec<u32>)> = Vec::new();
    for v2 in [false, true] {
        let old = make(v2, false);
        let name = if v2 { "v2" } else { "v1" };
        for turns in [1024, 64] {
            forms.push((format!("{name} loop, brake {turns}"), braked(&old, turns)));
        }
        forms.push((format!("{name} without a loop"), make(v2, true)));
    }
    for (name, w) in &forms {
        if let Some(dir) = std::env::var_os("OLDWOLF_EDGE_OUT") {
            let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(std::path::Path::new(&dir).join(format!("{}.spv", name.replace([' ', ','], "-"))), bytes).unwrap();
        }
        println!("{name}: loops {} first-lane reads {} shuffles {} ballots {}", count(w, 246), count(w, 338), count(w, 345), count(w, 339));
    }
    let gpu = Gpu::open().expect("open the card");
    let d = &gpu.device;
    let extent = vk::Extent3D { width: W, height: H, depth: 1 };
    let rt = Image::new(&gpu, 28, vk::ImageType::TYPE_2D, extent, 1, 1, 1).unwrap();
    let view_of = |i: &Image| unsafe {
        d.create_image_view(&vk::ImageViewCreateInfo::default().image(i.image).view_type(vk::ImageViewType::TYPE_2D)
            .format(i.format).subresource_range(i.range(i.aspect)), None).unwrap()
    };
    let rt_view = view_of(&rt);
    let back = Buffer::new(&gpu, u64::from(W * H * 4), Placement::Mapped).unwrap();
    let marks = Buffer::new(&gpu, 256, Placement::Local).unwrap();
    let small = vk::Extent3D { width: 4, height: 4, depth: 1 };
    let textures: Vec<_> = (0..4u8).map(|i| {
        let img = Image::new(&gpu, 28, vk::ImageType::TYPE_2D, small, 1, 1, 0).unwrap();
        let stg = Buffer::new(&gpu, 64, Placement::Mapped).unwrap();
        unsafe {
            let p = stg.mapping().unwrap().as_ptr().cast::<u8>();
            for b in 0..64 {
                p.add(b).write(if b % 4 == 3 { 255 } else { 40 + 50 * i });
            }
        }
        let view = view_of(&img);
        (img, stg, view)
    }).collect();
    unsafe {
        let sampler = d.create_sampler(&vk::SamplerCreateInfo::default(), None).unwrap();
        let stage = vk::ShaderStageFlags::ALL;
        let bind = |b, ty, n| vk::DescriptorSetLayoutBinding::default().binding(b).descriptor_type(ty).descriptor_count(n).stage_flags(stage);
        let bindings = [
            bind(BINDING_SAMPLED, vk::DescriptorType::SAMPLED_IMAGE, 64),
            bind(BINDING_SAMPLERS, vk::DescriptorType::SAMPLER, 4),
            bind(BINDING_USAGE, vk::DescriptorType::STORAGE_BUFFER, 1),
        ];
        let late = vk::DescriptorBindingFlags::PARTIALLY_BOUND | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND;
        let flags = [late, late, vk::DescriptorBindingFlags::empty()];
        let mut info = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
        let set_layout = d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL).bindings(&bindings).push_next(&mut info), None).unwrap();
        let ranges = [vk::PushConstantRange::default().stage_flags(stage).size(128)];
        let layout = d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default()
            .set_layouts(std::slice::from_ref(&set_layout)).push_constant_ranges(&ranges), None).unwrap();
        let size = |ty, n| vk::DescriptorPoolSize::default().ty(ty).descriptor_count(n);
        let sizes = [size(vk::DescriptorType::STORAGE_BUFFER, 1), size(vk::DescriptorType::SAMPLED_IMAGE, 64), size(vk::DescriptorType::SAMPLER, 4)];
        let pool = d.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default()
            .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND).max_sets(1).pool_sizes(&sizes), None).unwrap();
        let set = d.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool)
            .set_layouts(std::slice::from_ref(&set_layout))).unwrap()[0];
        let marks_info = [vk::DescriptorBufferInfo::default().buffer(marks.handle).range(256)];
        let images: Vec<_> = textures.iter().cycle().take(64).map(|t| vk::DescriptorImageInfo::default().image_view(t.2).image_layout(vk::ImageLayout::GENERAL)).collect();
        let sampler_info = [vk::DescriptorImageInfo::default().sampler(sampler); 4];
        let write = |b, ty| vk::WriteDescriptorSet::default().dst_set(set).dst_binding(b).descriptor_type(ty);
        d.update_descriptor_sets(&[
            write(BINDING_USAGE, vk::DescriptorType::STORAGE_BUFFER).buffer_info(&marks_info),
            write(BINDING_SAMPLED, vk::DescriptorType::SAMPLED_IMAGE).image_info(&images),
            write(BINDING_SAMPLERS, vk::DescriptorType::SAMPLER).image_info(&sampler_info),
        ], &[]);
        let vs_mod = d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&vs), None).unwrap();
        let pipelines: Vec<vk::Pipeline> = forms.iter().map(|(name, words)| {
            let ps_mod = d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None).unwrap();
            let part = |s, m| vk::PipelineShaderStageCreateInfo::default().stage(s).module(m).name(c"main");
            let stages = [part(vk::ShaderStageFlags::VERTEX, vs_mod), part(vk::ShaderStageFlags::FRAGMENT, ps_mod)];
            let vi = vk::PipelineVertexInputStateCreateInfo::default();
            let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let vp = [vk::Viewport { x: 0.0, y: 0.0, width: W as f32, height: H as f32, min_depth: 0.0, max_depth: 1.0 }];
            let sc = [vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: W, height: H } }];
            let vps = vk::PipelineViewportStateCreateInfo::default().viewports(&vp).scissors(&sc);
            let rs = vk::PipelineRasterizationStateCreateInfo::default().polygon_mode(vk::PolygonMode::FILL).cull_mode(vk::CullModeFlags::NONE).line_width(1.0);
            let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let att = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA)];
            let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&att);
            let format = [rt.format];
            let mut rend = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&format);
            let p = d.create_graphics_pipelines(vk::PipelineCache::null(), &[vk::GraphicsPipelineCreateInfo::default().stages(&stages)
                .vertex_input_state(&vi).input_assembly_state(&ia).viewport_state(&vps).rasterization_state(&rs).multisample_state(&ms)
                .color_blend_state(&cb).layout(layout).push_next(&mut rend)], None).unwrap_or_else(|e| panic!("{name}: {e:?}"))[0];
            d.destroy_shader_module(ps_mod, None);
            p
        }).collect();
        let cmds = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None).unwrap();
        let cmd = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(cmds)
            .level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1)).unwrap()[0];
        let fence = d.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
        let clock = d.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2), None).unwrap();
        let everything = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS).src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS).dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
        let mut first = true;
        let mut draw = |pso, cell: f32| -> f64 {
            d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).unwrap();
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();
            d.cmd_reset_query_pool(cmd, clock, 0, 2);
            if std::mem::take(&mut first) {
                for i in textures.iter().map(|t| &t.0).chain([&rt]) {
                    let b = [vk::ImageMemoryBarrier2::default().src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS).dst_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                        .old_layout(vk::ImageLayout::UNDEFINED).new_layout(vk::ImageLayout::GENERAL).image(i.image).subresource_range(i.range(i.aspect))];
                    d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b));
                }
                for (img, stg, _) in &textures {
                    let copy = [vk::BufferImageCopy::default().image_subresource(vk::ImageSubresourceLayers { aspect_mask: img.aspect, mip_level: 0, base_array_layer: 0, layer_count: 1 }).image_extent(small)];
                    d.cmd_copy_buffer_to_image(cmd, stg.handle, img.image, vk::ImageLayout::GENERAL, &copy);
                }
            }
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&everything));
            d.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, clock, 0);
            let att = [vk::RenderingAttachmentInfo::default().image_view(rt_view).image_layout(vk::ImageLayout::GENERAL)
                .load_op(vk::AttachmentLoadOp::CLEAR).store_op(vk::AttachmentStoreOp::STORE)];
            d.cmd_begin_rendering(cmd, &vk::RenderingInfo::default().layer_count(1).color_attachments(&att)
                .render_area(vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: W, height: H } }));
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pso);
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, layout, 0, &[set], &[]);
            let mut push = [0u8; 128];
            for (i, v) in [cell, W as f32, H as f32, 0.93].into_iter().enumerate() {
                push[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            d.cmd_push_constants(cmd, layout, stage, 0, &push);
            let cells = (W as f32 / cell) as u32 * (H as f32 / cell) as u32;
            d.cmd_draw(cmd, cells * 3, 1, 0, 0);
            d.cmd_end_rendering(cmd);
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&everything));
            d.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, clock, 1);
            let copy = [vk::BufferImageCopy::default().image_subresource(vk::ImageSubresourceLayers { aspect_mask: rt.aspect, mip_level: 0, base_array_layer: 0, layer_count: 1 }).image_extent(extent)];
            d.cmd_copy_image_to_buffer(cmd, rt.image, vk::ImageLayout::GENERAL, back.handle, &copy);
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&everything));
            d.end_command_buffer(cmd).unwrap();
            d.reset_fences(&[fence]).unwrap();
            let one = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            d.queue_submit2(gpu.queue, &[vk::SubmitInfo2::default().command_buffer_infos(&one)], fence).unwrap();
            d.wait_for_fences(&[fence], true, 10_000_000_000).unwrap();
            let mut at = [0u64; 2];
            d.get_query_pool_results(clock, 0, &mut at, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT).unwrap();
            (at[1] - at[0]) as f64 * f64::from(gpu.timestamp_period) / 1e6
        };
        let pixels = std::slice::from_raw_parts(back.mapping().unwrap().as_ptr().cast::<u8>(), (W * H * 4) as usize);
        for cell in [64.0f32, 16.0, 8.0, 4.0] {
            let mut want: Option<Vec<u8>> = None;
            for ((name, _), &pso) in forms.iter().zip(&pipelines).rev() {
                let mut ms: Vec<f64> = (0..7).map(|_| draw(pso, cell)).collect();
                ms.sort_by(f64::total_cmp);
                let other = want.get_or_insert_with(|| pixels.to_vec()).iter().zip(pixels).filter(|(a, b)| a != b).count();
                let drawn = pixels.chunks_exact(4).filter(|p| p[3] != 0).count();
                println!("triangles of {cell:>2} pixels | {name:<22} {:>8.3} ms | bytes unlike the first {other} | pixels drawn {drawn}", ms[3]);
            }
        }
        d.device_wait_idle().unwrap();
        std::process::exit(0); // the card's objects go with the process
    }
}

/// The listed programs that keep their loops (`guard` in programs.txt),
/// translated without them (`flat`): how many brakes stay, and what the steps
/// behind the translation still find. `OLDWOLF_TEST_RPF=<shaders.rpf>`.
#[test]
#[ignore]
fn edge_loop_flat_survey() {
    let rpf = std::fs::read(std::env::var("OLDWOLF_TEST_RPF").expect("OLDWOLF_TEST_RPF")).unwrap();
    let list: Vec<(String, Vec<u8>, String, crate::programs::Program)> = super::sgd5_containers(&rpf).filter_map(|(name, bytes)| {
        let hash = blake3::hash(&bytes).to_hex().to_string();
        let p = crate::programs::get(&hash);
        p.has("guard").then_some((name, bytes, hash, p))
    }).collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let said = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|s| for _ in 0..6 {
        s.spawn(|| while let Some((name, bytes, hash, p)) = list.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
            let make = |flat| crate::programs::with_v4(p.has("v4"), || super::with_v2(p.has("v2") || p.has("v4"), || {
                let mut n = 0;
                lower::compile_with_options(bytes, &mut |_| { n += 1; n - 1 }, p.loops, flat)
            }));
            let line = match (make(false), make(true)) {
                (Ok(mut a), Ok(mut b)) => {
                    let (raw_a, raw_b) = (a.words.len(), b.words.len());
                    let (lost_a, lost_b) = (crate::programs::finish(*p, &mut a.words), crate::programs::finish(*p, &mut b.words));
                    format!("{} loops {} -> {} first-lane reads {} -> {} words {raw_a} -> {raw_b} lost {lost_a:?} -> {lost_b:?} {name}",
                        &hash[..16], count(&a.words, 246), count(&b.words, 246), count(&a.words, 338), count(&b.words, 338))
                }
                (a, b) => format!("{} FAILS old {:?} flat {:?} {name}", &hash[..16], a.err(), b.err()),
            };
            said.lock().unwrap().push(line);
        });
    });
    let mut said = said.into_inner().unwrap();
    said.sort();
    println!("{}\n{} programs of {} listed", said.join("\n"), said.len(), list.len());
}
