//! Cross-platform `wgpu` Compute Backend (`Vulkan` / `Metal` / `DX12`)
//! Lowering `Zone + Money + Pattern + Turn` IR directly to GPU with exact `Money` settlement parity.

use std::sync::Mutex;

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

use crate::compiler::CompiledRule;
use crate::ir::{
    BlockKind, LoopTerminationSpec, LoopTransferSpec, PartitionMode, ScaleTriggerSpec,
    SubsetPatternKind, MAX_CARDS, MAX_TYPES,
};

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct GpuRuleHeader {
    pub num_seats: u32,
    pub num_types: u32,
    pub total_cards: u32,
    pub deal_per_seat: u32,

    pub aux0_cards: u32,
    pub aux1_cards: u32,
    pub source_tail_reserve: u32,
    pub max_steps_guard: u32,

    pub loop_arch: u32,
    pub partition_mode: u32,
    pub allow_pass: u32,
    pub termination_mode: u32,

    pub has_auction: u32,
    pub max_level: u32,
    pub redeal_max: u32,
    pub mult_cap: u32,

    pub init_money: i32,
    pub ante: i32,
    pub money_flags: u32,
    pub max_payout: i32,

    pub base_stake: i32,
    pub high_scale_min_money: i32,
    pub quad_instant_stake: i32,
    pub max_completions: u32,

    pub tier_scale_min_len: u32,
    pub batch_episodes: u32,
    pub base_seed_lo: u32,
    pub base_seed_hi: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct GpuCardMeta {
    pub suit: i32,
    pub eff_power: i32,
    pub seq_coord0: i32,
    pub seq_coord1: i32,
    pub init_count: u32,
    pub is_wild: u32,
    pub points: i32,
    pub pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable, Serialize, Deserialize)]
pub struct GpuEpisodeResult {
    pub steps: u32,
    pub winner_team: i32,
    pub seat0_money_delta: i32,
    pub final_mult: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GpuDeviceInfo {
    pub index: usize,
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub vendor: u32,
    pub device_id: u32,
}

struct PersistentGpuWorkspace {
    capacity_episodes: u32,
    uniform_buf: wgpu::Buffer,
    meta_buf: wgpu::Buffer,
    deck_buf: wgpu::Buffer,
    result_buf: wgpu::Buffer,
    staging_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

pub struct GpuComputeEngine {
    pub info: GpuDeviceInfo,
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    workspace: Mutex<PersistentGpuWorkspace>,
}

impl GpuComputeEngine {
    pub fn discover_all_hardware_gpus() -> Vec<Self> {
        let backends = wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12;
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends,
            ..Default::default()
        });

        let adapters = instance.enumerate_adapters(backends);
        let mut seen_hw = Vec::new();
        let mut engines = Vec::new();

        for adapter in adapters {
            let ainfo = adapter.get_info();
            if matches!(ainfo.device_type, wgpu::DeviceType::Cpu) {
                continue;
            }
            let lower_name = ainfo.name.to_lowercase();
            if lower_name.contains("llvmpipe")
                || lower_name.contains("lavapipe")
                || lower_name.contains("swiftshader")
            {
                continue;
            }

            let hw_key = (ainfo.vendor, ainfo.device, ainfo.name.clone());
            if seen_hw.contains(&hw_key) {
                continue;
            }
            seen_hw.push(hw_key);

            if let Some(engine) =
                pollster::block_on(Self::from_adapter(engines.len(), adapter, ainfo))
            {
                engines.push(engine);
            }
        }

        engines
    }

    async fn from_adapter(
        index: usize,
        adapter: wgpu::Adapter,
        ainfo: wgpu::AdapterInfo,
    ) -> Option<Self> {
        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("unicard-vm-gpu"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::downlevel_defaults(),
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .ok()?;

        let shader_src = include_str!("shader_vm.wgsl");
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("unicard_shader_vm"),
            source: wgpu::ShaderSource::Wgsl(shader_src.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("unicard_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BufferBindingType::Uniform.into_binding_type(),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BufferBindingType::Storage { read_only: true }.into_binding_type(),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BufferBindingType::Storage { read_only: true }.into_binding_type(),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BufferBindingType::Storage { read_only: false }.into_binding_type(),
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("unicard_pl"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("unicard_compute_pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let init_cap = 65536u32;
        let ws = Self::alloc_workspace(&device, &bind_group_layout, init_cap);

        let info = GpuDeviceInfo {
            index,
            name: ainfo.name,
            backend: format!("{:?}", ainfo.backend),
            device_type: format!("{:?}", ainfo.device_type),
            vendor: ainfo.vendor,
            device_id: ainfo.device,
        };

        Some(Self {
            info,
            device,
            queue,
            pipeline,
            bind_group_layout,
            workspace: Mutex::new(ws),
        })
    }

    fn alloc_workspace(
        device: &wgpu::Device,
        bgl: &wgpu::BindGroupLayout,
        capacity_episodes: u32,
    ) -> PersistentGpuWorkspace {
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rule_header"),
            size: std::mem::size_of::<GpuRuleHeader>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let meta_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("card_meta"),
            size: (MAX_TYPES * std::mem::size_of::<GpuCardMeta>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let deck_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("deck_template"),
            size: (MAX_CARDS * std::mem::size_of::<u32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let out_byte_size =
            (capacity_episodes as u64) * (std::mem::size_of::<GpuEpisodeResult>() as u64);
        let result_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("results_storage"),
            size: out_byte_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("results_staging"),
            size: out_byte_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("unicard_bg"),
            layout: bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: meta_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: deck_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: result_buf.as_entire_binding(),
                },
            ],
        });
        PersistentGpuWorkspace {
            capacity_episodes,
            uniform_buf,
            meta_buf,
            deck_buf,
            result_buf,
            staging_buf,
            bind_group,
        }
    }

    pub fn run_batch_rollouts(
        &self,
        rule: &CompiledRule,
        batch_episodes: u32,
        base_seed: u64,
    ) -> Result<(u64, usize), String> {
        if batch_episodes == 0 {
            return Ok((0, 0));
        }

        let mut ws = self.workspace.lock().unwrap();
        if batch_episodes > ws.capacity_episodes {
            *ws = Self::alloc_workspace(
                &self.device,
                &self.bind_group_layout,
                batch_episodes.next_power_of_two(),
            );
        }

        let (header, meta_arr, deck_arr) = build_gpu_rule_buffers(rule, batch_episodes, base_seed);
        self.queue
            .write_buffer(&ws.uniform_buf, 0, bytemuck::bytes_of(&header));
        self.queue
            .write_buffer(&ws.meta_buf, 0, bytemuck::cast_slice(&meta_arr));
        self.queue
            .write_buffer(&ws.deck_buf, 0, bytemuck::cast_slice(&deck_arr));

        let out_byte_size =
            (batch_episodes as u64) * (std::mem::size_of::<GpuEpisodeResult>() as u64);

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("unicard_enc"),
            });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("unicard_cpass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipeline);
            cpass.set_bind_group(0, &ws.bind_group, &[]);
            let workgroups = batch_episodes.div_ceil(64);
            cpass.dispatch_workgroups(workgroups, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&ws.result_buf, 0, &ws.staging_buf, 0, out_byte_size);
        self.queue.submit(Some(encoder.finish()));

        let slice = ws.staging_buf.slice(0..out_byte_size);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| format!("GPU channel error: {}", e))?
            .map_err(|e| format!("GPU buffer map error: {:?}", e))?;

        let data = slice.get_mapped_range();
        let results: &[GpuEpisodeResult] = bytemuck::cast_slice(&data);
        let mut total_steps = 0u64;
        for r in results {
            total_steps += r.steps as u64;
        }
        let len = results.len();
        drop(data);
        ws.staging_buf.unmap();

        Ok((total_steps, len))
    }
}

trait IntoBindingType {
    fn into_binding_type(self) -> wgpu::BindingType;
}

impl IntoBindingType for wgpu::BufferBindingType {
    fn into_binding_type(self) -> wgpu::BindingType {
        wgpu::BindingType::Buffer {
            ty: self,
            has_dynamic_offset: false,
            min_binding_size: None,
        }
    }
}

fn build_gpu_rule_buffers(
    rule: &CompiledRule,
    batch_episodes: u32,
    base_seed: u64,
) -> (GpuRuleHeader, [GpuCardMeta; MAX_TYPES], [u32; MAX_CARDS]) {
    let mut init_regs = [0i32; 16];
    for &(r, v) in &rule.spec.setup.init_regs {
        if (r as usize) < 16 {
            init_regs[r as usize] = v;
        }
    }
    let wild_mask = rule.compute_base_wild_mask(&init_regs);

    let mut meta_arr = [GpuCardMeta::default(); MAX_TYPES];
    let mut deck_arr = [0u32; MAX_CARDS];
    let mut cursor = 0usize;

    for c in &rule.spec.cards {
        let tid = c.id as usize;
        meta_arr[tid] = GpuCardMeta {
            suit: c.group as i32,
            eff_power: rule.compute_static_eff_rank(tid, &init_regs) as i32,
            seq_coord0: c.coords[0] as i32,
            seq_coord1: c.coords[1] as i32,
            init_count: c.count as u32,
            is_wild: u32::from((wild_mask & (1u128 << tid)) != 0),
            points: c.score as i32,
            pad1: 0,
        };
        for _ in 0..c.count {
            if cursor < MAX_CARDS {
                deck_arr[cursor] = tid as u32;
                cursor += 1;
            }
        }
    }

    let mut tier_scale_min_len = 4u32;
    for pat in &rule.spec.subset_patterns {
        if let SubsetPatternKind::UniformTupleScale { min_len, .. } = pat.kind {
            tier_scale_min_len = (min_len as u32).max(2);
            break;
        }
    }

    let mut loop_arch = 0u32;
    let mut allow_pass = 1u32;
    let mut termination_mode = 0u32;
    let mut has_auction = 0u32;
    let mut max_level = 3u32;
    let mut redeal_max = 0u32;
    let mut high_scale_min_money = -1i32;
    let mut base_stake = 10i32;
    let mut quad_instant_stake = 0i32;
    let mut max_completions = 1u32;
    let mut trig_zero_emits = false;
    let mut trig_single_emit = false;

    for blk in &rule.spec.blocks {
        match &blk.kind {
            BlockKind::SequentialAuction {
                max_level: ml,
                redeal_on_all_pass_max,
                ..
            } => {
                has_auction = 1;
                max_level = *ml as u32;
                redeal_max = *redeal_on_all_pass_max as u32;
            }
            BlockKind::SimultaneousOptions { options, .. } => {
                high_scale_min_money = options
                    .iter()
                    .find(|o| o.scale_factor >= 4)
                    .map(|o| o.min_money.clamp(0, i32::MAX as i64) as i32)
                    .unwrap_or(0);
            }
            BlockKind::SubsetCompareLoop {
                allow_pass: ap,
                scale_triggers,
                termination,
                transfer,
                ..
            } => {
                loop_arch = 0;
                allow_pass = u32::from(*ap);
                termination_mode = match termination {
                    LoopTerminationSpec::FirstReachesThreshold { .. } => 0,
                    LoopTerminationSpec::PartitionGroupAllFinished => 1,
                };
                for t in scale_triggers {
                    match t {
                        ScaleTriggerSpec::PivotWonAndOthersZeroEmits { .. } => {
                            trig_zero_emits = true;
                        }
                        ScaleTriggerSpec::NonPivotWonAndPivotAtMostOneEmit { .. } => {
                            trig_single_emit = true;
                        }
                    }
                }
                base_stake = match *transfer {
                    LoopTransferSpec::PivotAsymmetricZeroSum { unit_stake } => unit_stake as i32,
                    LoopTransferSpec::PartitionFinishOrder { both_top_stake, .. } => {
                        both_top_stake as i32
                    }
                    LoopTransferSpec::CapturedScoreDiff { stake_per_point } => {
                        stake_per_point as i32
                    }
                };
            }
            BlockKind::DrawInterruptLoop {
                self_partition_stake,
                quad_instant_stake: qis,
                max_completions: mc,
                ..
            } => {
                loop_arch = 1;
                base_stake = (*self_partition_stake) as i32;
                quad_instant_stake = (*qis) as i32;
                max_completions = (*mc).max(1) as u32;
            }
            _ => {}
        }
    }

    let m = &rule.spec.money;
    let money_flags = (!m.allow_negative as u32)
        | ((m.cap_win_by_own_money as u32) << 1)
        | ((m.ante_to_pot as u32) << 2)
        | ((trig_zero_emits as u32) << 3)
        | ((trig_single_emit as u32) << 4);

    let header = GpuRuleHeader {
        num_seats: rule.spec.num_seats as u32,
        num_types: rule.num_types as u32,
        total_cards: rule.total_cards as u32,
        deal_per_seat: rule.spec.setup.deal_per_seat as u32,
        aux0_cards: rule.spec.setup.aux0_cards as u32,
        aux1_cards: rule.spec.setup.aux1_cards as u32,
        source_tail_reserve: rule.spec.setup.source_tail_reserve as u32,
        max_steps_guard: rule.spec.max_steps_guard as u32,
        loop_arch,
        partition_mode: match rule.spec.partition_mode {
            PartitionMode::Independent => 0,
            PartitionMode::AlternatingPairs => 1,
            PartitionMode::DynamicPivotVsRest => 2,
        },
        allow_pass,
        termination_mode,
        has_auction,
        max_level,
        redeal_max,
        mult_cap: m.mult_cap.max(1) as u32,
        init_money: m.initial_balance.clamp(i32::MIN as i64, i32::MAX as i64) as i32,
        ante: m.ante.clamp(0, i32::MAX as i64) as i32,
        money_flags,
        max_payout: m
            .max_payout
            .unwrap_or(i32::MAX as i64)
            .clamp(0, i32::MAX as i64) as i32,
        base_stake,
        high_scale_min_money,
        quad_instant_stake,
        max_completions,
        tier_scale_min_len,
        batch_episodes,
        base_seed_lo: (base_seed & 0xFFFF_FFFF) as u32,
        base_seed_hi: (base_seed >> 32) as u32,
    };

    (header, meta_arr, deck_arr)
}
