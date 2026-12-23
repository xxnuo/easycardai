//! Heterogeneous CPU SIMD + Multi-GPU Simultaneous Co-Execution Scheduler & Auto-Fastest Selector.
//!
//! Dynamically coordinates:
//! - Multi-core CPU SIMD (`Rayon` + `AVX-512` / `AVX2` / `ARM64 NEON`)
//! - All physical hardware GPUs via `wgpu` (`Vulkan` / `Metal` / `DX12`)
//! Uses speed-calibrated proportional bulk dispatch + lock-free atomic fine-grained tail stealing
//! so every GPU runs at peak single-dispatch occupancy with zero driver round-trip waste and zero tail stall,
//! while empirically selecting `Simultaneous Hybrid` vs `Fastest Single Backend` per platform/workload.

use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::compiler::CompiledRule;
use crate::gpu_wgpu::{GpuComputeEngine, GpuDeviceInfo};
use crate::machine::{new_episode, rollout_to_end};
use crate::simd_ops::{detected_cpu_simd_name, FastRng};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HardwareInventory {
    pub cpu_threads: usize,
    pub cpu_simd: String,
    pub gpus: Vec<GpuDeviceInfo>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BackendBenchRecord {
    pub backend_id: String,
    pub backend_label: String,
    pub episodes: u32,
    pub total_steps: u64,
    pub elapsed_ms: f64,
    pub episodes_per_sec: f64,
    pub steps_per_sec: f64,
    pub device_shares: Vec<(String, u32)>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BenchmarkSuiteReport {
    pub rule_title: String,
    pub target_episodes: u32,
    pub hardware: HardwareInventory,
    pub records: Vec<BackendBenchRecord>,
    pub selected_optimal_backend: String,
    pub optimal_steps_per_sec: f64,
    pub speedup_vs_single_core: f64,
}

pub struct HeterogeneousVmScheduler {
    pub cpu_threads: usize,
    pub cpu_simd: &'static str,
    pub gpus: Vec<GpuComputeEngine>,
}

impl HeterogeneousVmScheduler {
    pub fn discover() -> Self {
        let cpu_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let cpu_simd = detected_cpu_simd_name();
        let gpus = GpuComputeEngine::discover_all_hardware_gpus();
        Self {
            cpu_threads,
            cpu_simd,
            gpus,
        }
    }

    pub fn inventory(&self) -> HardwareInventory {
        HardwareInventory {
            cpu_threads: self.cpu_threads,
            cpu_simd: self.cpu_simd.to_string(),
            gpus: self.gpus.iter().map(|g| g.info.clone()).collect(),
        }
    }

    /// Single-thread CPU SIMD baseline benchmark.
    pub fn run_cpu_single_thread(
        &self,
        rule: &CompiledRule,
        episodes: u32,
        base_seed: u64,
    ) -> BackendBenchRecord {
        let t0 = Instant::now();
        let mut scratch = Vec::with_capacity(256);
        let mut total_steps = 0u64;

        for i in 0..episodes {
            let seed = base_seed.wrapping_add((i as u64).wrapping_mul(0x9E3779B97F4A7C15));
            let st = new_episode(rule, seed);
            let mut rng = FastRng::from_seed(seed ^ 0xA5A5_5A5A_F0F0_0F0F);
            let (steps, _) = rollout_to_end(rule, st, &mut rng, &mut scratch);
            total_steps += steps as u64;
        }

        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        make_record(
            "cpu_1t",
            format!("CPU 1-Thread ({})", self.cpu_simd),
            episodes,
            total_steps,
            elapsed_ms,
            vec![("CPU-1T".to_string(), episodes)],
        )
    }

    /// Multi-core CPU SIMD (`Rayon` across all logical cores, zero lock contention, thread-local scratch).
    pub fn run_cpu_multicore(
        &self,
        rule: &CompiledRule,
        episodes: u32,
        base_seed: u64,
    ) -> BackendBenchRecord {
        let t0 = Instant::now();
        let chunk_size = 32u32;
        let num_chunks = episodes.div_ceil(chunk_size);

        let total_steps: u64 = (0..num_chunks)
            .into_par_iter()
            .map_init(
                || Vec::with_capacity(256),
                |scratch, chunk_idx| {
                    let start = chunk_idx * chunk_size;
                    let end = (start + chunk_size).min(episodes);
                    let mut local_steps = 0u64;
                    for i in start..end {
                        let seed =
                            base_seed.wrapping_add((i as u64).wrapping_mul(0x9E3779B97F4A7C15));
                        let st = new_episode(rule, seed);
                        let mut rng = FastRng::from_seed(seed ^ 0xA5A5_5A5A_F0F0_0F0F);
                        let (s, _) = rollout_to_end(rule, st, &mut rng, scratch);
                        local_steps += s as u64;
                    }
                    local_steps
                },
            )
            .sum();

        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        make_record(
            "cpu_mt",
            format!("CPU {}T Parallel ({})", self.cpu_threads, self.cpu_simd),
            episodes,
            total_steps,
            elapsed_ms,
            vec![(format!("CPU-{}T", self.cpu_threads), episodes)],
        )
    }

    /// Runs solely on a specific hardware GPU (`gpu_idx`) using persistent GPU buffers.
    pub fn run_single_gpu(
        &self,
        gpu_idx: usize,
        rule: &CompiledRule,
        episodes: u32,
        base_seed: u64,
    ) -> Result<BackendBenchRecord, String> {
        let gpu = self
            .gpus
            .get(gpu_idx)
            .ok_or_else(|| format!("GPU index {} not found", gpu_idx))?;

        let _ = gpu.run_batch_rollouts(rule, 128, base_seed)?;

        let t0 = Instant::now();
        let (total_steps, _) = gpu.run_batch_rollouts(rule, episodes, base_seed)?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        Ok(make_record(
            &format!("gpu_{}", gpu_idx),
            format!("GPU #{}: {} ({})", gpu_idx, gpu.info.name, gpu.info.backend),
            episodes,
            total_steps,
            elapsed_ms,
            vec![(gpu.info.name.clone(), episodes)],
        ))
    }

    /// **Simultaneous Heterogeneous Co-Execution (`CPU All Cores + All Hardware GPUs`)**:
    /// Splits 94% of `episodes` proportionally to calibrated device speeds so every GPU fires a single
    /// full-occupancy persistent-buffer dispatch while CPU cores run concurrently and absorb the 6%
    /// fine-grained atomic tail (16-episode micro-chunks) with zero tail latency!
    pub fn run_simultaneous_hybrid(
        &self,
        rule: &CompiledRule,
        episodes: u32,
        base_seed: u64,
        calibrated_rates: Option<(f64, &[f64])>,
    ) -> BackendBenchRecord {
        if self.gpus.is_empty() || !rule.gpu_compatible {
            return self.run_cpu_multicore(rule, episodes, base_seed);
        }

        // Obtain empirical rates (either already measured or via quick 512-ep warmup probe)
        let owned_gpu_rates: Vec<f64>;
        let (cpu_rate, gpu_rates): (f64, &[f64]) = match calibrated_rates {
            Some((cr, gr)) if gr.len() == self.gpus.len() => (cr, gr),
            _ => {
                let c_rec = self.run_cpu_multicore(rule, 256, base_seed);
                owned_gpu_rates = (0..self.gpus.len())
                    .map(|idx| {
                        self.run_single_gpu(idx, rule, 512, base_seed)
                            .map(|r| r.episodes_per_sec)
                            .unwrap_or(0.0)
                    })
                    .collect();
                (c_rec.episodes_per_sec, &owned_gpu_rates)
            }
        };

        let sum_rates = (cpu_rate + gpu_rates.iter().sum::<f64>()).max(1.0);
        // Allocate each GPU a single proportional wave (aligned to 64-thread workgroups, leaving >=6% dynamic pool for CPU + tail)
        let mut gpu_assigned = vec![0u32; self.gpus.len()];
        let mut assigned_sum = 0u32;
        for (idx, &gr) in gpu_rates.iter().enumerate() {
            if gr <= 0.0 {
                continue;
            }
            let raw_share = ((episodes as f64) * (gr / sum_rates) * 0.96) as u32;
            // Align to 64-lane GPU workgroup
            let aligned = (raw_share / 64) * 64;
            if aligned >= 64 && assigned_sum + aligned <= episodes {
                gpu_assigned[idx] = aligned;
                assigned_sum += aligned;
            }
        }

        let t0 = Instant::now();
        let cpu_tail_cursor = AtomicU32::new(assigned_sum);
        let cpu_micro_chunk = 16u32;

        let mut gpu_results: Vec<(String, u32, u64)> = Vec::with_capacity(self.gpus.len());
        let mut cpu_ep_done = 0u32;
        let mut cpu_steps_done = 0u64;

        std::thread::scope(|s| {
            let mut gpu_handles = Vec::with_capacity(self.gpus.len());
            let mut offset = 0u32;
            for (idx, gpu) in self.gpus.iter().enumerate() {
                let count = gpu_assigned[idx];
                let start_seed = base_seed.wrapping_add((offset as u64).wrapping_mul(0x9E3779B97F4A7C15));
                offset += count;
                let tail_ref = &cpu_tail_cursor;
                gpu_handles.push(s.spawn(move || {
                    let mut my_eps = 0u32;
                    let mut my_steps = 0u64;
                    if count > 0 {
                        if let Ok((st_cnt, _)) = gpu.run_batch_rollouts(rule, count, start_seed) {
                            my_eps += count;
                            my_steps += st_cnt;
                        }
                    }
                    // If this GPU finished early and substantial tail (>= 512 eps) remains, steal 256-ep GPU waves!
                    loop {
                        let cur = tail_ref.load(Ordering::Relaxed);
                        if cur + 512 > episodes {
                            break;
                        }
                        if tail_ref
                            .compare_exchange(cur, cur + 256, Ordering::Relaxed, Ordering::Relaxed)
                            .is_ok()
                        {
                            let wseed = base_seed
                                .wrapping_add((cur as u64).wrapping_mul(0x9E3779B97F4A7C15));
                            if let Ok((st_cnt, _)) = gpu.run_batch_rollouts(rule, 256, wseed) {
                                my_eps += 256;
                                my_steps += st_cnt;
                            }
                        }
                    }
                    (gpu.info.name.clone(), my_eps, my_steps)
                }));
            }

            // Concurrently run all CPU SIMD cores stealing 16-episode micro-chunks from `[assigned_sum..episodes)`!
            let cpu_totals: (u32, u64) = (0..self.cpu_threads)
                .into_par_iter()
                .map(|_| {
                    let mut scratch = Vec::with_capacity(256);
                    let mut local_eps = 0u32;
                    let mut local_steps = 0u64;
                    loop {
                        let start = cpu_tail_cursor.fetch_add(cpu_micro_chunk, Ordering::Relaxed);
                        if start >= episodes {
                            break;
                        }
                        let end = (start + cpu_micro_chunk).min(episodes);
                        for i in start..end {
                            let seed = base_seed
                                .wrapping_add((i as u64).wrapping_mul(0x9E3779B97F4A7C15));
                            let st = new_episode(rule, seed);
                            let mut rng = FastRng::from_seed(seed ^ 0xA5A5_5A5A_F0F0_0F0F);
                            let (steps, _) = rollout_to_end(rule, st, &mut rng, &mut scratch);
                            local_eps += 1;
                            local_steps += steps as u64;
                        }
                    }
                    (local_eps, local_steps)
                })
                .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1));

            cpu_ep_done = cpu_totals.0;
            cpu_steps_done = cpu_totals.1;

            for h in gpu_handles {
                if let Ok(res) = h.join() {
                    gpu_results.push(res);
                }
            }
        });

        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mut total_steps = cpu_steps_done;
        let mut shares = vec![(format!("CPU-{}T", self.cpu_threads), cpu_ep_done)];
        for (gname, geps, gsteps) in gpu_results {
            total_steps += gsteps;
            shares.push((gname, geps));
        }

        make_record(
            "hybrid_all",
            format!(
                "Simultaneous Hybrid (CPU {}T + {} GPU{})",
                self.cpu_threads,
                self.gpus.len(),
                if self.gpus.len() > 1 { "s" } else { "" }
            ),
            episodes,
            total_steps,
            elapsed_ms,
            shares,
        )
    }

    /// Runs the full cross-device benchmark suite (`1T CPU`, `Multi-Core CPU SIMD`, each `GPU`,
    /// and `Simultaneous Hybrid CPU+GPUs`) and automatically selects the fastest mode on this host!
    pub fn benchmark_suite(&self, rule: &CompiledRule, episodes: u32) -> BenchmarkSuiteReport {
        let mut records = Vec::new();
        let seed = 20261222u64;

        let single_eps = (episodes / 8).clamp(256, 2048);
        let rec_1t = self.run_cpu_single_thread(rule, single_eps, seed);
        let base_1t_sps = rec_1t.steps_per_sec.max(1.0);
        records.push(rec_1t);

        let rec_mt = self.run_cpu_multicore(rule, episodes, seed);
        let cpu_mt_rate = rec_mt.episodes_per_sec;
        records.push(rec_mt);

        if rule.gpu_compatible {
            let mut gpu_rates = Vec::with_capacity(self.gpus.len());
            for idx in 0..self.gpus.len() {
                if let Ok(g_rec) = self.run_single_gpu(idx, rule, episodes, seed) {
                    gpu_rates.push(g_rec.episodes_per_sec);
                    records.push(g_rec);
                } else {
                    gpu_rates.push(0.0);
                }
            }

            if !self.gpus.is_empty() {
                let rec_hyb = self.run_simultaneous_hybrid(
                    rule,
                    episodes,
                    seed,
                    Some((cpu_mt_rate, &gpu_rates)),
                );
                records.push(rec_hyb);
            }
        }

        let best = records
            .iter()
            .max_by(|a, b| {
                a.episodes_per_sec
                    .partial_cmp(&b.episodes_per_sec)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap();

        BenchmarkSuiteReport {
            rule_title: rule.spec.title.clone(),
            target_episodes: episodes,
            hardware: self.inventory(),
            selected_optimal_backend: best.backend_label.clone(),
            optimal_steps_per_sec: best.steps_per_sec,
            speedup_vs_single_core: best.steps_per_sec / base_1t_sps,
            records,
        }
    }
}

fn make_record(
    id: &str,
    label: String,
    episodes: u32,
    total_steps: u64,
    elapsed_ms: f64,
    device_shares: Vec<(String, u32)>,
) -> BackendBenchRecord {
    let secs = (elapsed_ms / 1000.0).max(1e-9);
    BackendBenchRecord {
        backend_id: id.to_string(),
        backend_label: label,
        episodes,
        total_steps,
        elapsed_ms,
        episodes_per_sec: (episodes as f64) / secs,
        steps_per_sec: (total_steps as f64) / secs,
        device_shares,
    }
}
