//! Zero-Copy C-ABI & Batch Tensor Rollout Bridge (`libunigame_vm` `cdylib` + Rust `BatchEnv`).
//!
//! Packs `|V| = 1024` closed-vocabulary observation token sequences, candidate action token
//! descriptors, legal action masks, and zero-sum payoffs directly into caller-owned contiguous
//! buffers (`uint16` / `uint8` / `float32` / `int8`) across `B` parallel episodes via `rayon`
//! with ZERO string allocations and ZERO game-specific priors.

use std::path::Path;
use std::slice;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use rayon::prelude::*;

use crate::compiler::CompiledRule;
use crate::ir::MAX_SEATS;
use crate::machine::{legal_actions, new_episode, step};
use crate::state::{VmAction, VmState};
use crate::tokenizer::{
    encode_action_tokens, encode_decision_frame, encode_history_step, encode_static_prefix,
    SymmetryPermuter, TokenHistoryStep, TOK_HISTORY_TRUNCATED, TOK_SEC_HISTORY,
};
use crate::ts_frontend::{compile_rule_source, compile_ts_file};

pub const ACTION_TOKEN_STRIDE: usize = 16;

struct EnvSlot {
    state: VmState,
    history: Vec<TokenHistoryStep>,
    legal_cache: Vec<VmAction>,
    perm: SymmetryPermuter,
    static_prefix: Vec<u16>,
    ep_counter: u64,
}

/// Parallel multi-episode vectorized environment writing directly into contiguous tensor slices.
pub struct BatchEnv {
    rule: Arc<CompiledRule>,
    slots: Vec<EnvSlot>,
    base_seed: AtomicU64,
    max_seq_len: usize,
    max_actions: usize,
    permute_symmetry: bool,
}

impl BatchEnv {
    pub fn new(
        rule: Arc<CompiledRule>,
        batch_size: usize,
        base_seed: u64,
        max_seq_len: usize,
        max_actions: usize,
        permute_symmetry: bool,
    ) -> Self {
        let b = batch_size.max(1);
        let seq_cap = max_seq_len.max(64);
        let act_cap = max_actions.max(2);
        let slots: Vec<EnvSlot> = (0..b)
            .into_par_iter()
            .map(|i| {
                let seed = mix_seed(base_seed, i as u64, 0);
                let st = new_episode(&rule, seed);
                let perm = SymmetryPermuter::from_seed(&rule, seed, permute_symmetry);
                let static_prefix = encode_static_prefix(&rule, &perm);
                let mut legal_cache = Vec::with_capacity(64);
                legal_actions(&rule, &st, &mut legal_cache);
                EnvSlot {
                    state: st,
                    history: Vec::with_capacity(128),
                    legal_cache,
                    perm,
                    static_prefix,
                    ep_counter: 1,
                }
            })
            .collect();
        Self {
            rule,
            slots,
            base_seed: AtomicU64::new(base_seed),
            max_seq_len: seq_cap,
            max_actions: act_cap,
            permute_symmetry,
        }
    }

    #[inline]
    pub fn batch_size(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    #[inline]
    pub fn max_actions(&self) -> usize {
        self.max_actions
    }

    pub fn reset(&mut self, base_seed: u64) {
        self.base_seed.store(base_seed, Ordering::Relaxed);
        let rule = &self.rule;
        let permute = self.permute_symmetry;
        self.slots.par_iter_mut().enumerate().for_each(|(i, slot)| {
            let seed = mix_seed(base_seed, i as u64, 0);
            slot.state = new_episode(rule, seed);
            slot.history.clear();
            slot.perm = SymmetryPermuter::from_seed(rule, seed, permute);
            slot.static_prefix = encode_static_prefix(rule, &slot.perm);
            slot.legal_cache.clear();
            legal_actions(rule, &slot.state, &mut slot.legal_cache);
            slot.ep_counter = 1;
        });
    }

    /// Encodes all `B` active decision states directly into caller-provided contiguous buffers:
    /// - `out_obs_tokens`: `[B * max_seq_len]` (`u16` in `0..1024`, right-padded with `0`)
    /// - `out_obs_lens`: `[B]` (`u16` actual sequence length `<= max_seq_len`)
    /// - `out_action_tokens`: `[B * max_actions * ACTION_TOKEN_STRIDE]` (`u16` in `0..1024`, right-padded with `0`)
    /// - `out_legal_mask`: `[B * max_actions]` (`u8` `1` if valid action slot else `0`)
    /// - `out_num_legal`: `[B]` (`u16` clamped legal action count `<= max_actions`)
    /// - `out_current_seat`: `[B]` (`u8` acting observer seat)
    #[allow(clippy::too_many_arguments)]
    pub fn encode_into(
        &mut self,
        out_obs_tokens: &mut [u16],
        out_obs_lens: &mut [u16],
        out_action_tokens: &mut [u16],
        out_legal_mask: &mut [u8],
        out_num_legal: &mut [u16],
        out_current_seat: &mut [u8],
    ) {
        let b = self.slots.len();
        let seq_cap = self.max_seq_len;
        let act_cap = self.max_actions;
        let act_row_elems = act_cap * ACTION_TOKEN_STRIDE;
        assert!(out_obs_tokens.len() >= b * seq_cap);
        assert!(out_obs_lens.len() >= b);
        assert!(out_action_tokens.len() >= b * act_row_elems);
        assert!(out_legal_mask.len() >= b * act_cap);
        assert!(out_num_legal.len() >= b);
        assert!(out_current_seat.len() >= b);

        let rule = &self.rule;
        self.slots
            .par_iter_mut()
            .zip(out_obs_tokens[..b * seq_cap].par_chunks_mut(seq_cap))
            .zip(out_obs_lens[..b].par_iter_mut())
            .zip(out_action_tokens[..b * act_row_elems].par_chunks_mut(act_row_elems))
            .zip(out_legal_mask[..b * act_cap].par_chunks_mut(act_cap))
            .zip(out_num_legal[..b].par_iter_mut())
            .zip(out_current_seat[..b].par_iter_mut())
            .for_each(
                |(
                    (((((slot, obs_row), obs_len_out), act_tok_row), mask_row), n_leg_out),
                    seat_out,
                )| {
                    if slot.legal_cache.is_empty() && !slot.state.is_terminal() {
                        legal_actions(rule, &slot.state, &mut slot.legal_cache);
                    }
                    let actor = slot.state.current_seat;
                    *seat_out = actor;
                    let obs_seat = Some(actor);

                    let decision = encode_decision_frame(rule, &slot.state, obs_seat, &slot.perm);
                    let p_len = slot.static_prefix.len();
                    let d_len = decision.len();

                    obs_row.fill(0);
                    let cur_gen = slot.state.redeal_count;
                    let mut step_chunks: Vec<Vec<u16>> = Vec::with_capacity(slot.history.len());
                    for ev in slot.history.iter().filter(|e| e.redeal_gen == cur_gen) {
                        let mut ch = Vec::with_capacity(12);
                        encode_history_step(ev, obs_seat, slot.state.num_seats, &slot.perm, &mut ch);
                        step_chunks.push(ch);
                    }
                    let raw_hist: usize = 1 + step_chunks.iter().map(|c| c.len()).sum::<usize>();
                    let mut cursor = 0usize;

                    if p_len + d_len + 2 >= seq_cap {
                        let take_p = p_len.min(seq_cap.saturating_sub(d_len));
                        obs_row[..take_p].copy_from_slice(&slot.static_prefix[..take_p]);
                        cursor += take_p;
                        let take_d = d_len.min(seq_cap - cursor);
                        obs_row[cursor..cursor + take_d].copy_from_slice(&decision[..take_d]);
                        cursor += take_d;
                    } else if p_len + raw_hist + d_len <= seq_cap {
                        obs_row[..p_len].copy_from_slice(&slot.static_prefix);
                        cursor += p_len;
                        obs_row[cursor] = TOK_SEC_HISTORY;
                        cursor += 1;
                        for ch in &step_chunks {
                            obs_row[cursor..cursor + ch.len()].copy_from_slice(ch);
                            cursor += ch.len();
                        }
                        obs_row[cursor..cursor + d_len].copy_from_slice(&decision);
                        cursor += d_len;
                    } else {
                        let budget = seq_cap - p_len - d_len;
                        obs_row[..p_len].copy_from_slice(&slot.static_prefix);
                        cursor += p_len;
                        obs_row[cursor] = TOK_SEC_HISTORY;
                        cursor += 1;
                        if budget >= 2 {
                            obs_row[cursor] = TOK_HISTORY_TRUNCATED;
                            cursor += 1;
                            let avail_tail = budget - 2;
                            let mut used = 0usize;
                            let mut start_idx = step_chunks.len();
                            for i in (0..step_chunks.len()).rev() {
                                if used + step_chunks[i].len() > avail_tail {
                                    break;
                                }
                                used += step_chunks[i].len();
                                start_idx = i;
                            }
                            for ch in &step_chunks[start_idx..] {
                                obs_row[cursor..cursor + ch.len()].copy_from_slice(ch);
                                cursor += ch.len();
                            }
                        }
                        obs_row[cursor..cursor + d_len].copy_from_slice(&decision);
                        cursor += d_len;
                    }
                    *obs_len_out = cursor as u16;

                    act_tok_row.fill(0);
                    mask_row.fill(0);
                    let n_leg = slot.legal_cache.len().min(act_cap);
                    *n_leg_out = n_leg as u16;
                    for a_idx in 0..n_leg {
                        mask_row[a_idx] = 1;
                        let atoks = encode_action_tokens(
                            &slot.legal_cache[a_idx],
                            obs_seat,
                            slot.state.num_seats,
                            &slot.perm,
                        );
                        let copy_n = atoks.len().min(ACTION_TOKEN_STRIDE);
                        let base = a_idx * ACTION_TOKEN_STRIDE;
                        act_tok_row[base..base + copy_n].copy_from_slice(&atoks[..copy_n]);
                    }
                },
            );
    }

    /// Steps all `B` episodes in parallel using `action_indices[0..B]`, writing terminal payoffs
    /// (`out_rewards [B * MAX_SEATS]`), `out_dones [B]`, and `out_winning_group [B]`.
    pub fn step_into(
        &mut self,
        action_indices: &[u16],
        auto_reset: bool,
        out_rewards: &mut [f32],
        out_dones: &mut [u8],
        out_winning_group: &mut [i8],
    ) {
        let b = self.slots.len();
        assert!(action_indices.len() >= b);
        assert!(out_rewards.len() >= b * MAX_SEATS);
        assert!(out_dones.len() >= b);
        assert!(out_winning_group.len() >= b);

        let rule = &self.rule;
        let base_seed = self.base_seed.load(Ordering::Relaxed);
        let permute = self.permute_symmetry;

        self.slots
            .par_iter_mut()
            .enumerate()
            .zip(out_rewards[..b * MAX_SEATS].par_chunks_mut(MAX_SEATS))
            .zip(out_dones[..b].par_iter_mut())
            .zip(out_winning_group[..b].par_iter_mut())
            .for_each(|((((i, slot), rew_row), done_out), wg_out)| {
                rew_row.fill(0.0);
                if !slot.state.is_terminal() {
                    if slot.legal_cache.is_empty() {
                        legal_actions(rule, &slot.state, &mut slot.legal_cache);
                    }
                    if !slot.legal_cache.is_empty() {
                        let pick = (action_indices[i] as usize).min(slot.legal_cache.len() - 1);
                        let act = slot.legal_cache[pick];
                        let h_ev = TokenHistoryStep::record_before_step(rule, &slot.state, act);
                        slot.history.push(h_ev);
                        let _ = step(rule, &mut slot.state, act);
                    }
                }

                let is_done = slot.state.is_terminal();
                *done_out = u8::from(is_done);
                *wg_out = slot.state.winning_group;

                if is_done {
                    for (s, dst) in rew_row
                        .iter_mut()
                        .enumerate()
                        .take(slot.state.num_seats as usize)
                    {
                        *dst = slot.state.money.net_delta[s] as f32;
                    }
                    if auto_reset {
                        let next_ep = slot.ep_counter;
                        slot.ep_counter = slot.ep_counter.wrapping_add(1);
                        let seed = mix_seed(base_seed, i as u64, next_ep);
                        slot.state = new_episode(rule, seed);
                        slot.history.clear();
                        slot.perm = SymmetryPermuter::from_seed(rule, seed, permute);
                        slot.static_prefix = encode_static_prefix(rule, &slot.perm);
                    }
                }
                slot.legal_cache.clear();
                if !slot.state.is_terminal() {
                    legal_actions(rule, &slot.state, &mut slot.legal_cache);
                }
            });
    }
}

#[inline]
fn mix_seed(base: u64, slot_idx: u64, ep_idx: u64) -> u64 {
    let mut z = base
        .wrapping_add(slot_idx.wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_add(ep_idx.wrapping_mul(0xBF58_476D_1CE4_E5B9));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

unsafe fn write_err_buf(err: &str, err_buf: *mut u8, err_cap: usize) {
    if err_buf.is_null() || err_cap == 0 {
        return;
    }
    let bytes = err.as_bytes();
    let n = bytes.len().min(err_cap.saturating_sub(1));
    std::ptr::copy_nonoverlapping(bytes.as_ptr(), err_buf, n);
    *err_buf.add(n) = 0;
}

pub struct RuleHandle {
    pub inner: Arc<CompiledRule>,
}

#[no_mangle]
pub unsafe extern "C" fn unigame_rule_compile_file(
    path_ptr: *const u8,
    path_len: usize,
    err_buf: *mut u8,
    err_cap: usize,
) -> *mut RuleHandle {
    if path_ptr.is_null() {
        write_err_buf("null path_ptr", err_buf, err_cap);
        return std::ptr::null_mut();
    }
    let Ok(path_str) = std::str::from_utf8(slice::from_raw_parts(path_ptr, path_len)) else {
        write_err_buf("invalid UTF-8 path", err_buf, err_cap);
        return std::ptr::null_mut();
    };
    match compile_ts_file(Path::new(path_str)) {
        Ok(rule) => Box::into_raw(Box::new(RuleHandle {
            inner: Arc::new(rule),
        })),
        Err(e) => {
            write_err_buf(&e, err_buf, err_cap);
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn unigame_rule_compile_source(
    src_ptr: *const u8,
    src_len: usize,
    name_ptr: *const u8,
    name_len: usize,
    err_buf: *mut u8,
    err_cap: usize,
) -> *mut RuleHandle {
    if src_ptr.is_null() || name_ptr.is_null() {
        write_err_buf("null src_ptr or name_ptr", err_buf, err_cap);
        return std::ptr::null_mut();
    }
    let (Ok(src), Ok(name)) = (
        std::str::from_utf8(slice::from_raw_parts(src_ptr, src_len)),
        std::str::from_utf8(slice::from_raw_parts(name_ptr, name_len)),
    ) else {
        write_err_buf("invalid UTF-8 source or virtual_name", err_buf, err_cap);
        return std::ptr::null_mut();
    };
    match compile_rule_source(src, name) {
        Ok(rule) => Box::into_raw(Box::new(RuleHandle {
            inner: Arc::new(rule),
        })),
        Err(e) => {
            write_err_buf(&e, err_buf, err_cap);
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn unigame_rule_num_seats(rule_ptr: *const RuleHandle) -> u8 {
    if rule_ptr.is_null() {
        0
    } else {
        let handle = &*rule_ptr;
        handle.inner.spec.num_seats
    }
}

#[no_mangle]
pub unsafe extern "C" fn unigame_rule_probe(rule_ptr: *const RuleHandle, out_probe_16: *mut f32) {
    if rule_ptr.is_null() || out_probe_16.is_null() {
        return;
    }
    let handle = &*rule_ptr;
    std::ptr::copy_nonoverlapping(handle.inner.rule_probe.as_ptr(), out_probe_16, 16);
}

#[no_mangle]
pub unsafe extern "C" fn unigame_rule_free(rule_ptr: *mut RuleHandle) {
    if !rule_ptr.is_null() {
        drop(Box::from_raw(rule_ptr));
    }
}

#[no_mangle]
pub unsafe extern "C" fn unigame_batch_create(
    rule_ptr: *const RuleHandle,
    batch_size: usize,
    base_seed: u64,
    max_seq_len: usize,
    max_actions: usize,
    permute_symmetry: bool,
) -> *mut BatchEnv {
    if rule_ptr.is_null() {
        return std::ptr::null_mut();
    }
    let env = BatchEnv::new(
        Arc::clone(&(*rule_ptr).inner),
        batch_size,
        base_seed,
        max_seq_len,
        max_actions,
        permute_symmetry,
    );
    Box::into_raw(Box::new(env))
}

#[no_mangle]
pub unsafe extern "C" fn unigame_batch_reset(env_ptr: *mut BatchEnv, base_seed: u64) {
    if !env_ptr.is_null() {
        (*env_ptr).reset(base_seed);
    }
}

#[no_mangle]
pub unsafe extern "C" fn unigame_batch_encode(
    env_ptr: *mut BatchEnv,
    out_obs_tokens: *mut u16,
    out_obs_lens: *mut u16,
    out_action_tokens: *mut u16,
    out_legal_mask: *mut u8,
    out_num_legal: *mut u16,
    out_current_seat: *mut u8,
) {
    if env_ptr.is_null() {
        return;
    }
    let env = &mut *env_ptr;
    let b = env.batch_size();
    let seq_cap = env.max_seq_len();
    let act_cap = env.max_actions();
    env.encode_into(
        slice::from_raw_parts_mut(out_obs_tokens, b * seq_cap),
        slice::from_raw_parts_mut(out_obs_lens, b),
        slice::from_raw_parts_mut(out_action_tokens, b * act_cap * ACTION_TOKEN_STRIDE),
        slice::from_raw_parts_mut(out_legal_mask, b * act_cap),
        slice::from_raw_parts_mut(out_num_legal, b),
        slice::from_raw_parts_mut(out_current_seat, b),
    );
}

#[no_mangle]
pub unsafe extern "C" fn unigame_batch_step(
    env_ptr: *mut BatchEnv,
    action_indices: *const u16,
    auto_reset: bool,
    out_rewards: *mut f32,
    out_dones: *mut u8,
    out_winning_group: *mut i8,
) {
    if env_ptr.is_null() || action_indices.is_null() {
        return;
    }
    let env = &mut *env_ptr;
    let b = env.batch_size();
    env.step_into(
        slice::from_raw_parts(action_indices, b),
        auto_reset,
        slice::from_raw_parts_mut(out_rewards, b * MAX_SEATS),
        slice::from_raw_parts_mut(out_dones, b),
        slice::from_raw_parts_mut(out_winning_group, b),
    );
}

#[no_mangle]
pub unsafe extern "C" fn unigame_batch_free(env_ptr: *mut BatchEnv) {
    if !env_ptr.is_null() {
        drop(Box::from_raw(env_ptr));
    }
}
