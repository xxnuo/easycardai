//! Cross-platform `wgpu` Compute Backend (`Vulkan` / `Metal` / `DX12`)
//! Lowering `Zone + Money + Pattern + Turn` IR directly to GPU with exact `Money` settlement parity.

use std::sync::Mutex;

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

use crate::compiler::CompiledRule;
use crate::ir::{
    AluBinOp, BlockKind, BoxAddr, CmpOp, CountSource, GuardCond, KeeperMicroOp, MatrixSettleSpec,
    PartitionMode, PlayerScheduleMode, RandomMicroOp, SeatRef, SeatTarget, SubsetPatternKind,
    VarDest, VarOperand, YieldDomain, YieldSchedule, MAX_CARDS, MAX_TYPES,
};
use crate::state::ZONE_AUX0;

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

    pub non_pivot_thresh_reg: i32,
    pub pad_hdr0: u32,
    pub pad_hdr1: u32,
    pub mult_cap: u32,

    pub init_money: i32,
    pub ante: i32,
    pub money_flags: u32,
    pub max_payout: i32,

    pub base_stake: i32,
    pub pad_hdr2: i32,
    pub quad_instant_stake: i32,
    pub max_completions: u32,

    pub tier_scale_min_len: u32,
    pub batch_episodes: u32,
    pub base_seed_lo: u32,
    pub base_seed_hi: u32,

    pub num_cfg_blocks: u32,
    pub prior_order_len: u32,
    pub pad_cfg0: u32,
    pub pad_cfg1: u32,

    pub cfg_ops: [[i32; 4]; 128],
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
                    label: Some("unigame-vm-gpu"),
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
            label: Some("unigame_shader_vm"),
            source: wgpu::ShaderSource::Wgsl(shader_src.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("unigame_bgl"),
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
            label: Some("unigame_pl"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("unigame_compute_pipeline"),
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
            label: Some("unigame_bg"),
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
                label: Some("unigame_enc"),
            });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("unigame_cpass"),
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
    let mut non_pivot_thresh_reg = -1i32;
    let mut base_stake = 10i32;
    let mut quad_instant_stake = 0i32;
    let mut max_completions = 1u32;
    let mut trig_zero_emits = false;
    let mut trig_single_emit = false;

    for blk in &rule.spec.blocks {
        match &blk.kind {
            BlockKind::PlayerYield { domain, .. } => match domain {
                YieldDomain::VpuSubsetCompare { allow_pass: ap, .. } => {
                    loop_arch = 0;
                    allow_pass = u32::from(*ap);
                }
                YieldDomain::VpuPartitionTurn { .. } => {
                    loop_arch = 1;
                }
                _ => {}
            },
            BlockKind::GuardJump {
                cond: GuardCond::CmpVars { op, lhs, rhs },
                ..
            } => {
                if matches!(lhs, VarOperand::PartitionGroupFinished(_))
                    || matches!(rhs, VarOperand::PartitionGroupFinished(_))
                {
                    termination_mode = 1;
                }
                if matches!(lhs, VarOperand::NonPivotEmitSum)
                    || matches!(rhs, VarOperand::NonPivotEmitSum)
                {
                    trig_zero_emits = true;
                }
                if matches!(lhs, VarOperand::EmitCount(SeatRef::PivotSeat))
                    || matches!(rhs, VarOperand::EmitCount(SeatRef::PivotSeat))
                {
                    trig_single_emit = true;
                }
                if matches!((op, lhs), (CmpOp::Ge, VarOperand::FinishCount)) {
                    if let VarOperand::Const(mc) = *rhs {
                        if mc >= 1 {
                            max_completions = mc as u32;
                        }
                    }
                }
            }
            BlockKind::KeeperOp { op, .. } => match op {
                KeeperMicroOp::RouteAfterSubsetEmit {
                    non_pivot_threshold_reg: Some(r),
                    ..
                } => {
                    non_pivot_thresh_reg = (*r).min(15) as i32;
                }
                KeeperMicroOp::SettleMatrix { rule: mrule } => match *mrule {
                    MatrixSettleSpec::PivotAsymmetricZeroSum { unit_stake } => {
                        base_stake = unit_stake as i32;
                    }
                    MatrixSettleSpec::PartitionFinishOrder { both_top_stake, .. } => {
                        base_stake = both_top_stake as i32;
                    }
                    MatrixSettleSpec::CapturedScoreDiff { stake_per_point } => {
                        base_stake = stake_per_point as i32;
                    }
                    MatrixSettleSpec::PartitionWin {
                        is_self: true,
                        stake,
                    } => {
                        base_stake = stake as i32;
                    }
                    MatrixSettleSpec::InstantAllUnfinished { stake }
                    | MatrixSettleSpec::DirectInterruptEdge { stake } => {
                        if stake > 0 {
                            quad_instant_stake = stake as i32;
                        }
                    }
                    _ => {}
                },
                _ => {}
            },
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
        non_pivot_thresh_reg,
        pad_hdr0: 0,
        pad_hdr1: 0,
        mult_cap: m.mult_cap.max(1) as u32,
        init_money: m.initial_balance.clamp(i32::MIN as i64, i32::MAX as i64) as i32,
        ante: m.ante.clamp(0, i32::MAX as i64) as i32,
        money_flags,
        max_payout: m
            .max_payout
            .unwrap_or(i32::MAX as i64)
            .clamp(0, i32::MAX as i64) as i32,
        base_stake,
        pad_hdr2: 0,
        quad_instant_stake,
        max_completions,
        tier_scale_min_len,
        batch_episodes,
        base_seed_lo: (base_seed & 0xFFFF_FFFF) as u32,
        base_seed_hi: (base_seed >> 32) as u32,
        num_cfg_blocks: rule.spec.blocks.len().min(64) as u32,
        prior_order_len: rule.spec.setup.prior_order.len() as u32,
        pad_cfg0: 0,
        pad_cfg1: 0,
        cfg_ops: encode_gpu_cfg_ops(rule),
    };

    (header, meta_arr, deck_arr)
}

fn enc_sr_gpu(rule: &CompiledRule, sr: SeatRef) -> i32 {
    let n = (rule.spec.num_seats as i32).max(1);
    match sr {
        SeatRef::Fixed(s) => (s as i32).clamp(0, n - 1),
        SeatRef::CurrentActor => 10,
        SeatRef::PivotSeat => 11,
        SeatRef::PriorOrderIndex(rel) => {
            let po = &rule.spec.setup.prior_order;
            if po.is_empty() {
                0
            } else {
                let idx = if rel >= 0 {
                    (rel as usize).min(po.len() - 1)
                } else {
                    po.len().saturating_sub(rel.unsigned_abs() as usize)
                };
                (po[idx] as i32).clamp(0, n - 1)
            }
        }
        SeatRef::FromGlobalVar(r) => 20 + (r as i32),
    }
}

fn enc_tgt_gpu(rule: &CompiledRule, t: SeatTarget) -> i32 {
    match t {
        SeatTarget::AllSeats => 0,
        SeatTarget::OneSeat(sr) => 100 + enc_sr_gpu(rule, sr),
        SeatTarget::OtherThan(sr) => 200 + enc_sr_gpu(rule, sr),
    }
}

fn enc_cs_gpu(cs: CountSource) -> i32 {
    match cs {
        CountSource::Fixed(k) => (k as i32).clamp(0, 64),
        CountSource::GlobalVar(r) => 100 + (r.min(15) as i32),
        CountSource::SeatVar(r) => 200 + (r.min(7) as i32),
    }
}

fn enc_vo_gpu(rule: &CompiledRule, vo: VarOperand) -> i32 {
    match vo {
        VarOperand::Const(v) => v.clamp(-500_000, 500_000),
        VarOperand::GlobalVar(r) => 1_000_000 + (r.min(15) as i32),
        VarOperand::SeatVar { seat, reg } => {
            1_001_000 + enc_sr_gpu(rule, seat) * 16 + (reg.min(7) as i32)
        }
        VarOperand::MoneyBalance(sr) => 1_002_000 + enc_sr_gpu(rule, sr),
        VarOperand::MoneyPot => 1_003_000,
        VarOperand::NumSeats => 1_004_000,
        VarOperand::SeatIndex(sr) => 1_005_000 + enc_sr_gpu(rule, sr),
        VarOperand::RedealCount => 1_006_000,
        VarOperand::LastActionOpCode => 1_007_000,
        VarOperand::LastActionActor => 1_008_000,
        VarOperand::LastActionTier => 1_009_000,
        VarOperand::LastActionParam => 1_010_000,
        VarOperand::BoxCount(b) => match b {
            BoxAddr::Global(g) if g == ZONE_AUX0 => 1_011_100,
            BoxAddr::SeatSlot { seat, .. } => 1_011_000 + enc_sr_gpu(rule, seat),
            _ => 0,
        },
        VarOperand::PartitionGroupOf(sr) => 1_012_000 + enc_sr_gpu(rule, sr),
        _ => 0,
    }
}

fn enc_yield_dest_gpu(dst: Option<VarDest>) -> i32 {
    match dst {
        None => -1,
        Some(VarDest::GlobalVar(r)) => r.min(15) as i32,
        Some(VarDest::SeatVar { reg, .. }) => 100 + (reg.min(7) as i32),
    }
}

fn enc_alu_dest_gpu(rule: &CompiledRule, dst: VarDest) -> i32 {
    match dst {
        VarDest::GlobalVar(r) => r.min(15) as i32,
        VarDest::SeatVar { target, reg } => {
            let sr_c = match target {
                SeatTarget::OneSeat(sr) => enc_sr_gpu(rule, sr),
                _ => 10,
            };
            100 + sr_c * 16 + (reg.min(7) as i32)
        }
    }
}

fn encode_gpu_cfg_ops(rule: &CompiledRule) -> [[i32; 4]; 128] {
    let mut ops = [[0i32; 4]; 128];
    let n_blks = rule.spec.blocks.len().min(64);
    for pc in 0..n_blks {
        let (e0, e1) = (rule.block_edges[pc].0 as i32, rule.block_edges[pc].1 as i32);
        let (w0, w1) = match &rule.spec.blocks[pc].kind {
            BlockKind::GuardJump {
                cond,
                set_pivot_on_true,
                ..
            } => {
                let piv = set_pivot_on_true.map_or(-1, |s| enc_sr_gpu(rule, s));
                match *cond {
                    GuardCond::PriorOrderMinLen(n) => ([1, 0, e0, e1], [n as i32, 0, 0, piv]),
                    GuardCond::RegAtLeast { reg, min_val } => {
                        ([1, 1, e0, e1], [reg as i32, min_val, 0, piv])
                    }
                    GuardCond::SeatVarAtLeast { seat, reg, min_val } => (
                        [1, 2, e0, e1],
                        [enc_sr_gpu(rule, seat), reg as i32, min_val, piv],
                    ),
                    GuardCond::SamePartitionGroup { a, b } => (
                        [1, 3, e0, e1],
                        [enc_sr_gpu(rule, a), enc_sr_gpu(rule, b), 0, piv],
                    ),
                    GuardCond::SeatCardCountAtLeast {
                        seat,
                        card_id,
                        min_count,
                    } => (
                        [1, 4, e0, e1],
                        [
                            enc_sr_gpu(rule, seat),
                            card_id as i32,
                            min_count as i32,
                            piv,
                        ],
                    ),
                    GuardCond::PartitionCardCountAtLeast {
                        seat,
                        card_id,
                        min_count,
                    } => (
                        [1, 14, e0, e1],
                        [
                            enc_sr_gpu(rule, seat),
                            card_id as i32,
                            min_count as i32,
                            piv,
                        ],
                    ),
                    GuardCond::CmpVars { op, lhs, rhs } => {
                        let cmp_code = match op {
                            CmpOp::Eq => 0,
                            CmpOp::Ne => 1,
                            CmpOp::Lt => 2,
                            CmpOp::Le => 3,
                            CmpOp::Gt => 4,
                            CmpOp::Ge => 5,
                        };
                        (
                            [1, 5, e0, e1],
                            [cmp_code, enc_vo_gpu(rule, lhs), enc_vo_gpu(rule, rhs), piv],
                        )
                    }
                    GuardCond::BoxSiteOccupied { .. } => ([1, 0, e0, e1], [0, 0, 0, piv]),
                }
            }
            BlockKind::KeeperOp { op, .. } => match op {
                KeeperMicroOp::SetGlobalVar { reg, val, add, .. } => (
                    [5, i32::from(*add), *reg as i32, e0],
                    [0, *val, 0, 0],
                ),
                KeeperMicroOp::SetSeatVar {
                    target,
                    reg,
                    val,
                    add,
                    ..
                } => (
                    [5, 2 + i32::from(*add), *reg as i32, e0],
                    [enc_tgt_gpu(rule, *target), *val, 0, 0],
                ),
                KeeperMicroOp::SetVisVar { .. }
                | KeeperMicroOp::ExposeBox { .. }
                | KeeperMicroOp::ConfigCardMask { .. } => ([5, 4, 0, e0], [0, 0, 0, 0]),
                KeeperMicroOp::AluCompute {
                    dst,
                    op: bin,
                    lhs,
                    rhs,
                    ..
                } => {
                    let dst_enc = enc_alu_dest_gpu(rule, *dst);
                    let bin_code = match *bin {
                        AluBinOp::Add => 0,
                        AluBinOp::Sub => 1,
                        AluBinOp::Mul => 2,
                        AluBinOp::Div => 3,
                        AluBinOp::Mod => 4,
                        AluBinOp::Min => 5,
                        AluBinOp::Max => 6,
                        AluBinOp::BitAnd => 7,
                        AluBinOp::BitOr => 8,
                        AluBinOp::CmpEq => 9,
                        AluBinOp::CmpGt => 10,
                        AluBinOp::CmpGe => 11,
                    };
                    (
                        [5, 5, dst_enc, e0],
                        [
                            bin_code,
                            enc_vo_gpu(rule, *lhs),
                            enc_vo_gpu(rule, *rhs),
                            0,
                        ],
                    )
                }
                KeeperMicroOp::SetCurrentSeat { seat, step_offset } => (
                    [5, 6, *step_offset as i32, e0],
                    [enc_sr_gpu(rule, *seat), 0, 0, 0],
                ),
                KeeperMicroOp::SetPartition {
                    target,
                    group,
                    set_pivot,
                    ..
                } => {
                    let grp_c = match *group {
                        VarOperand::Const(g) => g,
                        _ => 0,
                    };
                    (
                        [5, 7, grp_c, e0],
                        [enc_tgt_gpu(rule, *target), i32::from(*set_pivot), 0, 0],
                    )
                }
                KeeperMicroOp::SetPartitionByVar {
                    seat_var,
                    group,
                    set_pivot,
                    ..
                } => {
                    let grp_c = match *group {
                        VarOperand::Const(g) => g,
                        _ => 0,
                    };
                    let sv_reg = match *seat_var {
                        VarOperand::GlobalVar(r) => r.min(15) as i32,
                        _ => 0,
                    };
                    (
                        [5, 8, grp_c, e0],
                        [sv_reg, i32::from(*set_pivot), 0, 0],
                    )
                }
                KeeperMicroOp::ScaleMoney {
                    target_seat,
                    factor,
                    is_floor,
                } => (
                    [5, 9, i32::from(*is_floor), e0],
                    [
                        target_seat.map_or(-1, |s| enc_sr_gpu(rule, s)),
                        enc_vo_gpu(rule, *factor),
                        0,
                        0,
                    ],
                ),
                KeeperMicroOp::ApplySeatMultipliers {
                    factor_seat_reg, ..
                } => (
                    [5, 10, (*factor_seat_reg).min(7) as i32, e0],
                    [0, 0, 0, 0],
                ),
                KeeperMicroOp::ResetSubsetRound { set_actor_to_pivot } => (
                    [5, 11, i32::from(*set_actor_to_pivot), e0],
                    [0, 0, 0, 0],
                ),
                KeeperMicroOp::FindCardHolder { card_id, out_var } => {
                    let r_out = match *out_var {
                        VarDest::GlobalVar(r) => r.min(15) as i32,
                        VarDest::SeatVar { reg, .. } => reg.min(7) as i32,
                    };
                    ([5, 12, *card_id as i32, e0], [r_out, 0, 0, 0])
                }
                KeeperMicroOp::MoveBox {
                    from_box,
                    to_box,
                    ring_offset,
                    set_pivot_to,
                    ..
                } => {
                    let piv = set_pivot_to.map_or(-1, |s| enc_sr_gpu(rule, s));
                    if matches!(from_box, BoxAddr::Global(g) if *g == ZONE_AUX0) {
                        let dst_sr = match *to_box {
                            BoxAddr::SeatSlot { seat, .. } => enc_sr_gpu(rule, seat),
                            BoxAddr::Global(_) => 11,
                        };
                        ([6, -1, dst_sr, e0], [0, 0, piv, 0])
                    } else {
                        let fs = match *from_box {
                            BoxAddr::SeatSlot { slot, .. } => slot as i32,
                            BoxAddr::Global(_) => 0,
                        };
                        let ts = match *to_box {
                            BoxAddr::SeatSlot { slot, .. } => slot as i32,
                            BoxAddr::Global(_) => 0,
                        };
                        (
                            [6, fs, ts, e0],
                            [
                                ring_offset.unwrap_or(0) as i32,
                                i32::from(ring_offset.is_some()),
                                piv,
                                0,
                            ],
                        )
                    }
                }
                _ => ([0, 0, 255, 255], [0, 0, 0, 0]),
            },
            BlockKind::RandomOp { op, .. } => match op {
                RandomMicroOp::ShuffleBox { .. } => ([7, 0, 0, e0], [0, 0, 0, 0]),
                RandomMicroOp::RollVar {
                    seat,
                    reg,
                    min_val,
                    max_val,
                    ..
                } => {
                    let (sk, s_enc) = match *seat {
                        Some(sr) => (2, enc_sr_gpu(rule, sr)),
                        None => (1, 0),
                    };
                    ([7, sk, *reg as i32, e0], [s_enc, *min_val, *max_val, 0])
                }
                RandomMicroOp::RedealEpisode => ([7, 3, 0, e0], [0, 0, 0, 0]),
                RandomMicroOp::PermutePartitions { .. } | RandomMicroOp::DrawBox { .. } => {
                    ([7, 0, 0, e0], [0, 0, 0, 0])
                }
            },
            BlockKind::PlayerSelect {
                mode,
                from_box,
                to_box,
                selector,
                set_pivot_to,
                ..
            } => {
                let is_sim = i32::from(matches!(mode, PlayerScheduleMode::SimultaneousAll));
                let from_sr = match *from_box {
                    BoxAddr::SeatSlot { seat, .. } => enc_sr_gpu(rule, seat),
                    BoxAddr::Global(_) => 10,
                };
                let to_sr = match *to_box {
                    BoxAddr::SeatSlot { seat, .. } => enc_sr_gpu(rule, seat),
                    BoxAddr::Global(_) => 10,
                };
                let piv = set_pivot_to.map_or(-1, |s| enc_sr_gpu(rule, s));
                (
                    [8, is_sim, enc_cs_gpu(selector.min_count), e0],
                    [enc_cs_gpu(selector.max_count), from_sr, to_sr, piv],
                )
            }
            BlockKind::PlayerYield {
                schedule, domain, ..
            } => match domain {
                YieldDomain::DiscreteOptions {
                    options,
                    allow_pass,
                    instant_max_if_card_count,
                    out_var,
                    out_tier_var,
                } => {
                    let is_sim = i32::from(matches!(schedule, YieldSchedule::SimultaneousAll));
                    if options.iter().any(|o| o.min_var_gt.is_some()) {
                        let max_param = options.iter().map(|o| o.param).max().unwrap_or(1).max(1);
                        let min_vo = options
                            .iter()
                            .find_map(|o| o.min_var_gt)
                            .map_or(0, |vo| enc_vo_gpu(rule, vo));
                        let (icid, icnt) =
                            instant_max_if_card_count.map_or((255i32, 0i32), |(c, k)| {
                                (c as i32, k as i32)
                            });
                        let inst_packed = i32::from(*allow_pass) | (icid << 8) | (icnt << 16);
                        (
                            [9, is_sim * 2, max_param, e0],
                            [
                                min_vo,
                                enc_yield_dest_gpu(Some(*out_var)),
                                inst_packed,
                                enc_yield_dest_gpu(*out_tier_var),
                            ],
                        )
                    } else {
                        let n_opts = options.len().clamp(1, 4) as i32;
                        let mut packed_params = n_opts << 28;
                        let mut packed_tiers = 0i32;
                        let mut high_min_money = 0i32;
                        for (idx, o) in options.iter().take(4).enumerate() {
                            packed_params |= (o.param.clamp(0, 127) & 0x7F) << (idx * 7);
                            packed_tiers |= ((o.tier_tag as i32) & 0x3F) << (idx * 6);
                            if o.min_money > 0 {
                                high_min_money =
                                    high_min_money.max(o.min_money.clamp(0, i32::MAX as i64) as i32);
                            }
                        }
                        (
                            [9, is_sim * 2 + 1, packed_params, e0],
                            [
                                high_min_money,
                                enc_yield_dest_gpu(Some(*out_var)),
                                packed_tiers,
                                enc_yield_dest_gpu(*out_tier_var),
                            ],
                        )
                    }
                }
                _ => ([0, 0, 255, 255], [0, 0, 0, 0]),
            },
            _ => ([0, 0, 255, 255], [0, 0, 0, 0]),
        };
        ops[pc * 2] = w0;
        ops[pc * 2 + 1] = w1;
    }
    ops
}
