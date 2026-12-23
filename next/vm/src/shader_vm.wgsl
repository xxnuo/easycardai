// Universal Zero-Prior 5-Primitive Card VM Compute Kernel (WGSL)
// Target Backend for Vulkan (Intel / AMD / NVIDIA / Adreno), Metal (Apple M1..M4), and DX12.
//
// Executes lowered `Card + Zone + Money + Pattern + Block` bytecode with exact `Money` ledger semantics.

struct GpuRuleHeader {
    num_seats: u32,
    num_types: u32,
    total_cards: u32,
    deal_per_seat: u32,

    aux0_cards: u32,
    aux1_cards: u32,
    source_tail_reserve: u32,
    max_steps_guard: u32,

    loop_arch: u32,
    partition_mode: u32,
    allow_pass: u32,
    termination_mode: u32,

    has_auction: u32,
    max_level: u32,
    redeal_max: u32,
    mult_cap: u32,

    init_money: i32,
    ante: i32,
    money_flags: u32,
    max_payout: i32,

    base_stake: i32,
    high_scale_min_money: i32,
    quad_instant_stake: i32,
    max_completions: u32,

    tier_scale_min_len: u32,
    batch_episodes: u32,
    base_seed_lo: u32,
    base_seed_hi: u32,

    num_cfg_blocks: u32,
    prior_order_len: u32,
    pad_cfg0: u32,
    pad_cfg1: u32,

    cfg_ops: array<vec4<i32>, 32>,
}

struct GpuCardMeta {
    suit: i32,
    eff_power: i32,
    seq_coord0: i32,
    seq_coord1: i32,
    init_count: u32,
    is_wild: u32,
    points: i32,
    pad1: u32,
}

struct GpuEpisodeResult {
    steps: u32,
    winner_team: i32,
    seat0_money_delta: i32,
    final_mult: u32,
}

@group(0) @binding(0) var<uniform> rule: GpuRuleHeader;
@group(0) @binding(1) var<storage, read> card_meta: array<GpuCardMeta, 128>;
@group(0) @binding(2) var<storage, read> deck_template: array<u32, 384>;
@group(0) @binding(3) var<storage, read_write> results: array<GpuEpisodeResult>;

fn rng_next(state: ptr<function, vec2<u32>>) -> u32 {
    var x = (*state).x;
    var y = (*state).y;
    x ^= x << 13u;
    x ^= x >> 17u;
    x ^= x << 5u;
    y = y * 1664525u + 1013904223u;
    (*state).x = x + y;
    (*state).y = y ^ x;
    return (*state).x;
}

fn rng_bounded(state: ptr<function, vec2<u32>>, bound: u32) -> u32 {
    if (bound <= 1u) {
        return 0u;
    }
    return rng_next(state) % bound;
}

fn get_hand_count(hands: ptr<function, array<u32, 128>>, seat: u32, tid: u32) -> u32 {
    let idx = seat * 32u + (tid >> 2u);
    let shift = (tid & 3u) * 8u;
    return ((*hands)[idx] >> shift) & 0xFFu;
}

fn add_hand_count(hands: ptr<function, array<u32, 128>>, seat: u32, tid: u32, delta: i32) {
    let idx = seat * 32u + (tid >> 2u);
    let shift = (tid & 3u) * 8u;
    let cur = i32(((*hands)[idx] >> shift) & 0xFFu);
    let nxt = u32(max(0, cur + delta)) & 0xFFu;
    let clear_mask = ~(0xFFu << shift);
    (*hands)[idx] = ((*hands)[idx] & clear_mask) | (nxt << shift);
}

fn gpu_resolve_sr(code: i32, cur_s: u32, piv_s: u32, n_seats: u32) -> u32 {
    if (code == 10) { return cur_s % n_seats; }
    if (code == 11) { return piv_s % n_seats; }
    return u32(clamp(code, 0, i32(n_seats) - 1));
}

fn gpu_eval_cs(cs: i32, s: u32, regs: ptr<function, array<i32, 16>>, sregs: ptr<function, array<i32, 32>>) -> u32 {
    if (cs >= 200) { return u32(clamp((*sregs)[s * 8u + u32(min(7, cs - 200))], 0, 64)); }
    if (cs >= 100) { return u32(clamp((*regs)[u32(min(15, cs - 100))], 0, 64)); }
    return u32(clamp(cs, 0, 64));
}

fn gpu_pick_and_move_k(
    src_h: ptr<function, array<u32, 128>>,
    src_s: u32,
    dst_h: ptr<function, array<u32, 128>>,
    dst_s: u32,
    k: u32,
    num_types: u32,
    rng: ptr<function, vec2<u32>>
) -> u32 {
    var moved = 0u;
    for (var pick_i = 0u; pick_i < k; pick_i = pick_i + 1u) {
        var chosen: i32 = -1;
        var seen = 0u;
        for (var t = 0u; t < num_types; t = t + 1u) {
            let c = get_hand_count(src_h, src_s, t);
            if (c > 0u) {
                seen = seen + c;
                if (rng_bounded(rng, seen) < c) {
                    chosen = i32(t);
                }
            }
        }
        if (chosen < 0) { break; }
        add_hand_count(src_h, src_s, u32(chosen), -1);
        add_hand_count(dst_h, dst_s, u32(chosen), 1);
        moved = moved + 1u;
    }
    return moved;
}

// Single-edge bilateral `Money` transfer enforcing max_payout, bankruptcy floor, and own-money win cap!
fn gpu_money_transfer_edge(
    bal: ptr<function, array<i32, 4>>,
    cap: ptr<function, array<i32, 4>>,
    delta: ptr<function, array<i32, 4>>,
    payer: u32,
    payee: u32,
    raw_amt: i32
) {
    if (raw_amt <= 0 || payer == payee) {
        return;
    }
    var amt = min(raw_amt, rule.max_payout);
    if ((rule.money_flags & 1u) != 0u) {
        amt = min(amt, max(0, (*bal)[payer]));
    }
    if ((rule.money_flags & 2u) != 0u) {
        amt = min(amt, max(0, (*cap)[payee]));
    }
    if (amt > 0) {
        (*bal)[payer] = (*bal)[payer] - amt;
        (*delta)[payer] = (*delta)[payer] - amt;
        (*bal)[payee] = (*bal)[payee] + amt;
        (*delta)[payee] = (*delta)[payee] + amt;
    }
}

// 1-vs-Many / Many-vs-1 proportional `Money` settlement (matches `MoneyLedger::transfer_matrix`!)
fn gpu_settle_center_edges(
    bal: ptr<function, array<i32, 4>>,
    cap: ptr<function, array<i32, 4>>,
    delta: ptr<function, array<i32, 4>>,
    n_seats: u32,
    center: u32,
    center_won: bool,
    stakes: array<i32, 4>
) {
    var d = array<i32, 4>(0, 0, 0, 0);
    var sum_d = 0;
    for (var s = 0u; s < n_seats; s = s + 1u) {
        if (s == center) {
            continue;
        }
        var v = min(max(0, stakes[s]), rule.max_payout);
        if (center_won && (rule.money_flags & 1u) != 0u) {
            v = min(v, max(0, (*bal)[s]));
        }
        d[s] = v;
        sum_d = sum_d + v;
    }
    if (sum_d <= 0) {
        return;
    }
    if (center_won) {
        // Center is payee -> check anti-arbitrage own-money cap (`bit 1`)
        if ((rule.money_flags & 2u) != 0u) {
            let wcap = max(0, (*cap)[center]);
            if (sum_d > wcap) {
                for (var s = 0u; s < n_seats; s = s + 1u) {
                    if (s != center && d[s] > 0) {
                        d[s] = (d[s] * wcap) / sum_d;
                    }
                }
            }
        }
        for (var s = 0u; s < n_seats; s = s + 1u) {
            if (s != center && d[s] > 0) {
                (*bal)[s] = (*bal)[s] - d[s];
                (*delta)[s] = (*delta)[s] - d[s];
                (*bal)[center] = (*bal)[center] + d[s];
                (*delta)[center] = (*delta)[center] + d[s];
            }
        }
    } else {
        // Center is payer -> check bankruptcy floor (`bit 0`) then payee caps (`bit 1`)
        if ((rule.money_flags & 1u) != 0u) {
            let avail = max(0, (*bal)[center]);
            if (sum_d > avail) {
                for (var s = 0u; s < n_seats; s = s + 1u) {
                    if (s != center && d[s] > 0) {
                        d[s] = (d[s] * avail) / sum_d;
                    }
                }
            }
        }
        for (var s = 0u; s < n_seats; s = s + 1u) {
            if (s != center && d[s] > 0) {
                if ((rule.money_flags & 2u) != 0u) {
                    d[s] = min(d[s], max(0, (*cap)[s]));
                }
                (*bal)[center] = (*bal)[center] - d[s];
                (*delta)[center] = (*delta)[center] - d[s];
                (*bal)[s] = (*bal)[s] + d[s];
                (*delta)[s] = (*delta)[s] + d[s];
            }
        }
    }
}

fn reg3_get(v: vec4<u32>, t: u32) -> u32 {
    let lane = t / 10u;
    let shift = (t % 10u) * 3u;
    if (lane == 0u) { return (v.x >> shift) & 7u; }
    if (lane == 1u) { return (v.y >> shift) & 7u; }
    if (lane == 2u) { return (v.z >> shift) & 7u; }
    return (v.w >> shift) & 7u;
}

fn reg3_sub(v: vec4<u32>, t: u32, amt: u32) -> vec4<u32> {
    let lane = t / 10u;
    let shift = (t % 10u) * 3u;
    let sub_val = amt << shift;
    var r = v;
    if (lane == 0u) { r.x = r.x - sub_val; }
    else if (lane == 1u) { r.y = r.y - sub_val; }
    else if (lane == 2u) { r.z = r.z - sub_val; }
    else { r.w = r.w - sub_val; }
    return r;
}

fn check_tile_win_gpu(
    hands: ptr<function, array<u32, 128>>,
    seat: u32,
    extra_tid: i32,
    num_types: u32
) -> bool {
    let n_t = min(num_types, 40u);
    if (extra_tid >= 0) {
        let et = u32(extra_tid);
        let c_et = get_hand_count(hands, seat, et);
        if (c_et == 0u) {
            let s_e = card_meta[et].suit;
            let sc_e = card_meta[et].seq_coord0;
            if (s_e < 0 || sc_e < 1) {
                return false;
            }
            var has_adj = false;
            if (et >= 1u && card_meta[et - 1u].suit == s_e && get_hand_count(hands, seat, et - 1u) > 0u) {
                has_adj = true;
            } else if ((et + 1u) < n_t && card_meta[et + 1u].suit == s_e && get_hand_count(hands, seat, et + 1u) > 0u) {
                has_adj = true;
            }
            if (!has_adj) {
                return false;
            }
        }
    }

    var packed = vec4<u32>(0u, 0u, 0u, 0u);
    var total = 0u;
    var odd_cnt = 0u;
    var isolated_nonseq = 0u;
    var pair_cand_mask_lo = 0u;
    var pair_cand_mask_hi = 0u;

    for (var t = 0u; t < n_t; t = t + 1u) {
        var c = get_hand_count(hands, seat, t);
        if (i32(t) == extra_tid) {
            c = c + 1u;
        }
        if (c > 0u) {
            total = total + c;
            if ((c & 1u) != 0u) {
                odd_cnt = odd_cnt + 1u;
            }
            if (card_meta[t].seq_coord0 < 0 && (c == 1u || c == 4u)) {
                isolated_nonseq = isolated_nonseq + 1u;
            }
            if (c >= 2u) {
                if (t < 32u) {
                    pair_cand_mask_lo = pair_cand_mask_lo | (1u << t);
                } else {
                    pair_cand_mask_hi = pair_cand_mask_hi | (1u << (t - 32u));
                }
            }
            let lane = t / 10u;
            let shift = (t % 10u) * 3u;
            let bits = (c & 7u) << shift;
            if (lane == 0u) { packed.x = packed.x | bits; }
            else if (lane == 1u) { packed.y = packed.y | bits; }
            else if (lane == 2u) { packed.z = packed.z | bits; }
            else { packed.w = packed.w | bits; }
        }
    }

    if (total == 14u && odd_cnt == 0u) {
        return true;
    }
    if (total < 2u || ((total - 2u) % 3u) != 0u || isolated_nonseq > 0u) {
        return false;
    }

    for (var head = 0u; head < n_t; head = head + 1u) {
        let has_pair = select(
            (pair_cand_mask_hi & (1u << (head - 32u))) != 0u,
            (pair_cand_mask_lo & (1u << head)) != 0u,
            head < 32u
        );
        if (!has_pair) {
            continue;
        }
        var work = reg3_sub(packed, head, 2u);
        var ok = true;
        for (var i = 0u; i < n_t; i = i + 1u) {
            var ci = reg3_get(work, i);
            if (ci >= 3u) {
                work = reg3_sub(work, i, 3u);
                ci = ci - 3u;
            }
            if (ci > 0u) {
                let s_i = card_meta[i].suit;
                let sc_i = card_meta[i].seq_coord0;
                if (s_i >= 0 && sc_i >= 1 && sc_i <= 7 && (i + 2u) < n_t) {
                    if (card_meta[i + 1u].suit == s_i && card_meta[i + 2u].suit == s_i &&
                        reg3_get(work, i + 1u) >= ci && reg3_get(work, i + 2u) >= ci) {
                        work = reg3_sub(work, i, ci);
                        work = reg3_sub(work, i + 1u, ci);
                        work = reg3_sub(work, i + 2u, ci);
                    } else {
                        ok = false;
                        break;
                    }
                } else {
                    ok = false;
                    break;
                }
            }
        }
        if (ok) {
            return true;
        }
    }
    return false;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ep_idx = gid.x;
    if (ep_idx >= rule.batch_episodes) {
        return;
    }

    var rng = vec2<u32>(
        rule.base_seed_lo ^ (ep_idx * 747796405u + 2891336453u),
        rule.base_seed_hi ^ ((ep_idx + 1u) * 277803737u)
    );
    let _w = rng_next(&rng);

    let n_seats = min(rule.num_seats, 4u);
    let tot = min(rule.total_cards, 384u);

    // 1. Initialize First-Class `Money` Ledger + Opening Ante
    var money_bal = array<i32, 4>(rule.init_money, rule.init_money, rule.init_money, rule.init_money);
    var money_cap = array<i32, 4>(0, 0, 0, 0);
    var money_delta = array<i32, 4>(0, 0, 0, 0);
    var seat_mult = array<i32, 4>(1, 1, 1, 1);
    var pot = 0;

    for (var s = 0u; s < n_seats; s = s + 1u) {
        if (rule.ante > 0) {
            var paid = rule.ante;
            if ((rule.money_flags & 1u) != 0u) {
                paid = min(paid, max(0, money_bal[s]));
            }
            money_bal[s] = money_bal[s] - paid;
            money_delta[s] = money_delta[s] - paid;
            if ((rule.money_flags & 4u) != 0u) {
                pot = pot + paid;
            }
        }
        money_cap[s] = max(0, money_bal[s]);
    }

    // 2. Deal & Optional All-Pass Redeal Loop
    var deck: array<u32, 384>;
    var hands: array<u32, 128>;
    var tmp_hands: array<u32, 128>;
    var hand_totals = array<u32, 4>(0u, 0u, 0u, 0u);
    var tmp_totals = array<u32, 4>(0u, 0u, 0u, 0u);
    var regs: array<i32, 16>;
    var seat_regs: array<i32, 32>;
    var team_id = array<u32, 4>(0u, 1u, 2u, 3u);
    var leader = 0u;
    var mult = 1u;
    var steps = 0u;
    var cur = 0u;
    var redeals = 0u;

    loop {
        for (var i = 0u; i < tot; i = i + 1u) { deck[i] = deck_template[i]; }
        for (var i = tot - 1u; i > 0u; i = i - 1u) {
            let j = rng_bounded(&rng, i + 1u);
            let tmp = deck[i]; deck[i] = deck[j]; deck[j] = tmp;
        }
        for (var k = 0u; k < 128u; k = k + 1u) { hands[k] = 0u; tmp_hands[k] = 0u; }
        for (var r = 0u; r < 16u; r = r + 1u) { regs[r] = 0; }
        for (var sr = 0u; sr < 32u; sr = sr + 1u) { seat_regs[sr] = 0; }
        for (var s = 0u; s < 4u; s = s + 1u) {
            hand_totals[s] = 0u; tmp_totals[s] = 0u;
            team_id[s] = select(s, s & 1u, rule.partition_mode == 1u);
        }
        cur = 0u;
        for (var s = 0u; s < n_seats; s = s + 1u) {
            for (var c = 0u; c < rule.deal_per_seat; c = c + 1u) {
                if (cur < tot) {
                    add_hand_count(&hands, s, deck[cur], 1);
                    hand_totals[s] = hand_totals[s] + 1u;
                    cur = cur + 1u;
                }
            }
        }
        leader = rng_bounded(&rng, n_seats);

        var pc: i32 = 0;
        var do_redeal = false;
        for (var cfg_guard = 0u; cfg_guard < 32u; cfg_guard = cfg_guard + 1u) {
            if (pc < 0 || u32(pc) >= rule.num_cfg_blocks) { break; }
            let w0 = rule.cfg_ops[u32(pc) * 2u];
            let w1 = rule.cfg_ops[u32(pc) * 2u + 1u];
            let op_t = w0.x;
            if (op_t == 0) { break; }
            if (op_t == 1) {
                let gk = w0.y;
                var cond = false;
                if (gk == 0) { cond = i32(rule.prior_order_len) >= w1.x; }
                else if (gk == 1) { cond = regs[u32(clamp(w1.x, 0, 15))] >= w1.y; }
                else if (gk == 2) { let gs = gpu_resolve_sr(w1.x, leader, leader, n_seats); cond = seat_regs[gs * 8u + u32(clamp(w1.y, 0, 7))] >= w1.z; }
                else if (gk == 3) { cond = team_id[gpu_resolve_sr(w1.x, leader, leader, n_seats)] == team_id[gpu_resolve_sr(w1.y, leader, leader, n_seats)]; }
                else { let gs = gpu_resolve_sr(w1.x, leader, leader, n_seats); cond = i32(get_hand_count(&hands, gs, u32(max(0, w1.y)))) >= w1.z; }
                if (cond && w1.w >= 0) { leader = gpu_resolve_sr(w1.w, leader, leader, n_seats); }
                pc = select(w0.w, w0.z, cond);
            } else if (op_t == 2) {
                var best_bid = 0u; var has_bidder = false; var winner = leader;
                for (var turn = 0u; turn < n_seats; turn = turn + 1u) {
                    let s = (leader + turn) % n_seats;
                    steps = steps + 1u;
                    if (best_bid < u32(max(1, w0.y)) && (rng_next(&rng) & 1u) == 1u) {
                        best_bid = best_bid + 1u; winner = s; has_bidder = true;
                        mult = min(rule.mult_cap, max(mult, best_bid));
                    }
                }
                if (!has_bidder && redeals < u32(max(0, w0.z))) { redeals = redeals + 1u; do_redeal = true; break; }
                leader = winner;
                if (rule.partition_mode == 2u) {
                    for (var s = 0u; s < n_seats; s = s + 1u) { team_id[s] = select(1u, 0u, s == leader); }
                }
                for (var b = 0u; b < rule.aux0_cards; b = b + 1u) {
                    if (cur < tot) { add_hand_count(&hands, leader, deck[cur], 1); hand_totals[leader] = hand_totals[leader] + 1u; cur = cur + 1u; }
                }
                pc = w0.w;
            } else if (op_t == 3) {
                for (var s = 0u; s < n_seats; s = s + 1u) {
                    steps = steps + 1u;
                    let max_opt = select(2u, 3u, money_bal[s] >= w0.y);
                    let pick = rng_bounded(&rng, max_opt);
                    seat_mult[s] = select(select(1, 2, pick == 1u), 4, pick == 2u);
                }
                pc = w0.z;
            } else if (op_t == 4) {
                let k_rot = u32(max(1, w0.y));
                let off = u32(max(1, w0.z));
                for (var s = 0u; s < n_seats; s = s + 1u) {
                    steps = steps + 1u;
                    let mv = gpu_pick_and_move_k(&hands, s, &tmp_hands, s, min(k_rot, hand_totals[s]), rule.num_types, &rng);
                    hand_totals[s] = hand_totals[s] - mv; tmp_totals[s] = tmp_totals[s] + mv;
                }
                for (var s = 0u; s < n_seats; s = s + 1u) {
                    let dst = (s + off) % n_seats;
                    for (var t = 0u; t < rule.num_types; t = t + 1u) {
                        let c = get_hand_count(&tmp_hands, s, t);
                        if (c > 0u) { add_hand_count(&tmp_hands, s, t, -i32(c)); add_hand_count(&hands, dst, t, i32(c)); hand_totals[dst] = hand_totals[dst] + c; }
                    }
                    tmp_totals[s] = 0u;
                }
                pc = w0.w;
            } else if (op_t == 5) {
                let sk = w0.y; let rg = u32(clamp(w0.z, 0, 15));
                if (sk == 0) { regs[rg] = w1.y; }
                else if (sk == 1) { regs[rg] = regs[rg] + w1.y; }
                else if (sk == 2 || sk == 3) {
                    let srg = min(7u, rg); let tc = w1.x;
                    for (var s = 0u; s < n_seats; s = s + 1u) {
                        var hit = tc == 0;
                        if (tc >= 100 && tc < 200) { hit = s == gpu_resolve_sr(tc - 100, leader, leader, n_seats); }
                        else if (tc >= 200) { hit = s != gpu_resolve_sr(tc - 200, leader, leader, n_seats); }
                        if (hit) {
                            let idx = s * 8u + srg;
                            seat_regs[idx] = select(w1.y, seat_regs[idx] + w1.y, sk == 3);
                        }
                    }
                }
                pc = w0.w;
            } else if (op_t == 6) {
                let off_i = w1.x;
                for (var s = 0u; s < n_seats; s = s + 1u) {
                    let dst = u32(((i32(s) + off_i) % i32(n_seats) + i32(n_seats)) % i32(n_seats));
                    for (var t = 0u; t < rule.num_types; t = t + 1u) {
                        let c = get_hand_count(&tmp_hands, s, t);
                        if (c > 0u) { add_hand_count(&tmp_hands, s, t, -i32(c)); add_hand_count(&hands, dst, t, i32(c)); hand_totals[dst] = hand_totals[dst] + c; }
                    }
                    tmp_totals[s] = 0u;
                }
                if (w1.z >= 0) { leader = gpu_resolve_sr(w1.z, leader, leader, n_seats); }
                pc = w0.w;
            } else if (op_t == 7) {
                if (w0.y == 1 || w0.y == 2) {
                    let span = u32(max(1, w1.z - w1.y + 1));
                    let rv = w1.y + i32(rng_bounded(&rng, span));
                    if (w0.y == 1) { regs[u32(clamp(w0.z, 0, 15))] = rv; }
                    else { let gs = gpu_resolve_sr(w1.x, leader, leader, n_seats); seat_regs[gs * 8u + u32(clamp(w0.z, 0, 7))] = rv; }
                }
                pc = w0.w;
            } else if (op_t == 8) {
                if (w0.y == 1) {
                    for (var s = 0u; s < n_seats; s = s + 1u) {
                        steps = steps + 1u;
                        let lo = min(hand_totals[s], gpu_eval_cs(w0.z, s, &regs, &seat_regs));
                        let hi = clamp(gpu_eval_cs(w1.x, s, &regs, &seat_regs), lo, hand_totals[s]);
                        let k_sel = lo + rng_bounded(&rng, (hi - lo) + 1u);
                        let mv = gpu_pick_and_move_k(&hands, s, &tmp_hands, s, k_sel, rule.num_types, &rng);
                        hand_totals[s] = hand_totals[s] - mv; tmp_totals[s] = tmp_totals[s] + mv;
                    }
                } else {
                    let src_s = gpu_resolve_sr(w1.y, leader, leader, n_seats);
                    let dst_s = gpu_resolve_sr(w1.z, leader, leader, n_seats);
                    steps = steps + 1u;
                    let lo = min(hand_totals[src_s], gpu_eval_cs(w0.z, src_s, &regs, &seat_regs));
                    let hi = clamp(gpu_eval_cs(w1.x, src_s, &regs, &seat_regs), lo, hand_totals[src_s]);
                    let k_sel = lo + rng_bounded(&rng, (hi - lo) + 1u);
                    if (src_s != dst_s) {
                        let mv = gpu_pick_and_move_k(&hands, src_s, &hands, dst_s, k_sel, rule.num_types, &rng);
                        hand_totals[src_s] = hand_totals[src_s] - mv; hand_totals[dst_s] = hand_totals[dst_s] + mv;
                    }
                    if (w1.w >= 0) { leader = gpu_resolve_sr(w1.w, leader, leader, n_seats); }
                }
                pc = w0.w;
            } else {
                break;
            }
        }
        if (do_redeal) { continue; }
        break;
    }

    cur = cur + rule.aux1_cards;
    let stock_end = tot - min(tot - cur, rule.source_tail_reserve);

    var winner_team: i32 = -1;
    var cur_seat = leader;
    var play_counts = array<u32, 4>(0u, 0u, 0u, 0u);

    if (rule.loop_arch == 0u) {
        var finished_mask = 0u;
        var last_occupied = false;
        var last_owner = leader;
        var last_tier = 0u;
        var last_key: i32 = -999;
        var last_mult_req = 1u;
        var passes = 0u;

        while (steps < rule.max_steps_guard) {
            steps = steps + 1u;

            var chosen_tid: i32 = -1;
            var chosen_cnt: u32 = 0u;
            var chosen_tier: u32 = 0u;
            var chosen_key: i32 = -999;
            var num_cands = 0u;

            if (!last_occupied) {
                for (var t = 0u; t < rule.num_types; t = t + 1u) {
                    let c = get_hand_count(&hands, cur_seat, t);
                    if (c > 0u) {
                        num_cands = num_cands + 1u;
                        if (rng_bounded(&rng, num_cands) == 0u) {
                            chosen_tid = i32(t);
                            chosen_cnt = c;
                            chosen_tier = select(0u, 1u, c >= rule.tier_scale_min_len);
                            chosen_key = card_meta[t].eff_power;
                        }
                    }
                }
            } else {
                if (rule.allow_pass != 0u) {
                    num_cands = 1u;
                }
                for (var t = 0u; t < rule.num_types; t = t + 1u) {
                    let c = get_hand_count(&hands, cur_seat, t);
                    if (c == 0u) {
                        continue;
                    }
                    let ep = card_meta[t].eff_power;
                    if (last_tier == 0u && c >= last_mult_req && ep > last_key) {
                        num_cands = num_cands + 1u;
                        if (rng_bounded(&rng, num_cands) == 0u) {
                            chosen_tid = i32(t);
                            chosen_cnt = last_mult_req;
                            chosen_tier = 0u;
                            chosen_key = ep;
                        }
                    } else if (c >= rule.tier_scale_min_len) {
                        let btier = 1u + (c - rule.tier_scale_min_len);
                        if (btier > last_tier || (btier == last_tier && ep > last_key)) {
                            num_cands = num_cands + 1u;
                            if (rng_bounded(&rng, num_cands) == 0u) {
                                chosen_tid = i32(t);
                                chosen_cnt = c;
                                chosen_tier = btier;
                                chosen_key = ep;
                            }
                        }
                    }
                }
            }

            if (chosen_tid < 0) {
                passes = passes + 1u;
                var active_left = 0u;
                for (var s = 0u; s < n_seats; s = s + 1u) {
                    if ((finished_mask & (1u << s)) == 0u) {
                        active_left = active_left + 1u;
                    }
                }
                let owner_done = (finished_mask & (1u << last_owner)) != 0u;
                let need_p = select(max(1u, active_left - 1u), active_left, owner_done);
                if (passes >= need_p) {
                    last_occupied = false;
                    passes = 0u;
                }
            } else {
                let ut = u32(chosen_tid);
                add_hand_count(&hands, cur_seat, ut, -i32(chosen_cnt));
                hand_totals[cur_seat] = hand_totals[cur_seat] - chosen_cnt;
                play_counts[cur_seat] = play_counts[cur_seat] + 1u;
                if (chosen_tier >= 1u) {
                    mult = min(rule.mult_cap, mult * 2u);
                }
                last_occupied = true;
                last_owner = cur_seat;
                last_tier = chosen_tier;
                last_key = chosen_key;
                last_mult_req = chosen_cnt;
                passes = 0u;

                if (hand_totals[cur_seat] == 0u) {
                    finished_mask = finished_mask | (1u << cur_seat);
                    let my_t = team_id[cur_seat];
                    if (rule.termination_mode == 0u) {
                        winner_team = i32(my_t);
                        break;
                    } else {
                        var team_done = true;
                        for (var s = 0u; s < n_seats; s = s + 1u) {
                            if (team_id[s] == my_t && (finished_mask & (1u << s)) == 0u) {
                                team_done = false;
                            }
                        }
                        if (team_done) {
                            winner_team = i32(my_t);
                            break;
                        }
                    }
                }
            }

            for (var step_s = 1u; step_s <= n_seats; step_s = step_s + 1u) {
                let cand_s = (cur_seat + step_s) % n_seats;
                if ((finished_mask & (1u << cand_s)) == 0u) {
                    cur_seat = cand_s;
                    break;
                }
            }
        }

        // Exact `Money` Settlement with Spring / Anti-Spring triggers!
        if (winner_team >= 0) {
            let leader_won = i32(team_id[leader]) == winner_team;
            if (leader_won && (rule.money_flags & 8u) != 0u) {
                var opp_plays = 0u;
                for (var s = 0u; s < n_seats; s = s + 1u) {
                    if (s != leader) {
                        opp_plays = opp_plays + play_counts[s];
                    }
                }
                if (opp_plays == 0u) {
                    mult = min(rule.mult_cap, mult * 2u);
                }
            } else if (!leader_won && (rule.money_flags & 16u) != 0u && play_counts[leader] <= 1u) {
                mult = min(rule.mult_cap, mult * 2u);
            }

            if (rule.partition_mode == 2u) {
                var stakes = array<i32, 4>(0, 0, 0, 0);
                for (var s = 0u; s < n_seats; s = s + 1u) {
                    if (s != leader) {
                        stakes[s] = rule.base_stake * i32(mult) * seat_mult[leader] * seat_mult[s];
                    }
                }
                gpu_settle_center_edges(&money_bal, &money_cap, &money_delta, n_seats, leader, leader_won, stakes);
            } else {
                let stake = rule.base_stake * i32(mult);
                for (var s = 0u; s < n_seats; s = s + 1u) {
                    if (i32(team_id[s]) != winner_team) {
                        let w = (s + 1u) % n_seats;
                        gpu_money_transfer_edge(&money_bal, &money_cap, &money_delta, s, w, stake);
                    }
                }
            }
        }
    } else {
        var finished_mask = 0u;
        var win_count = 0u;
        var need_draw = true;
        let max_w = max(1u, rule.max_completions);

        while (steps < rule.max_steps_guard) {
            if (need_draw) {
                if (cur >= stock_end) {
                    break;
                }
                let drawn_t = deck[cur];
                cur = cur + 1u;
                add_hand_count(&hands, cur_seat, drawn_t, 1);
                hand_totals[cur_seat] = hand_totals[cur_seat] + 1u;
            }
            steps = steps + 1u;

            if (check_tile_win_gpu(&hands, cur_seat, -1, rule.num_types)) {
                if (win_count == 0u) {
                    winner_team = i32(team_id[cur_seat]);
                    if (pot > 0) {
                        money_bal[cur_seat] = money_bal[cur_seat] + pot;
                        money_delta[cur_seat] = money_delta[cur_seat] + pot;
                        pot = 0;
                    }
                }
                var stakes = array<i32, 4>(0, 0, 0, 0);
                for (var s = 0u; s < n_seats; s = s + 1u) {
                    if (s != cur_seat && (finished_mask & (1u << s)) == 0u) {
                        stakes[s] = rule.base_stake * i32(mult);
                    }
                }
                gpu_settle_center_edges(&money_bal, &money_cap, &money_delta, n_seats, cur_seat, true, stakes);
                finished_mask = finished_mask | (1u << cur_seat);
                win_count = win_count + 1u;
                if (win_count >= max_w || win_count + 1u >= n_seats) {
                    break;
                }
                for (var step_s = 1u; step_s <= n_seats; step_s = step_s + 1u) {
                    let cand_s = (cur_seat + step_s) % n_seats;
                    if ((finished_mask & (1u << cand_s)) == 0u) {
                        cur_seat = cand_s;
                        break;
                    }
                }
                need_draw = true;
                continue;
            }

            var disc_t = 0u;
            var seen = 0u;
            for (var t = 0u; t < rule.num_types; t = t + 1u) {
                if (get_hand_count(&hands, cur_seat, t) > 0u) {
                    seen = seen + 1u;
                    if (rng_bounded(&rng, seen) == 0u) {
                        disc_t = t;
                    }
                }
            }
            add_hand_count(&hands, cur_seat, disc_t, -1);
            hand_totals[cur_seat] = hand_totals[cur_seat] - 1u;

            var claimed = false;
            var ron_seat = 99u;
            for (var offset = 1u; offset < n_seats; offset = offset + 1u) {
                let resp = (cur_seat + offset) % n_seats;
                if ((finished_mask & (1u << resp)) == 0u && check_tile_win_gpu(&hands, resp, i32(disc_t), rule.num_types)) {
                    ron_seat = resp;
                    break;
                }
            }
            if (ron_seat < n_seats) {
                steps = steps + 1u;
                if (win_count == 0u) {
                    winner_team = i32(team_id[ron_seat]);
                    if (pot > 0) {
                        money_bal[ron_seat] = money_bal[ron_seat] + pot;
                        money_delta[ron_seat] = money_delta[ron_seat] + pot;
                        pot = 0;
                    }
                }
                gpu_money_transfer_edge(&money_bal, &money_cap, &money_delta, cur_seat, ron_seat, rule.base_stake * 3 * i32(mult));
                finished_mask = finished_mask | (1u << ron_seat);
                win_count = win_count + 1u;
                if (win_count >= max_w || win_count + 1u >= n_seats) {
                    break;
                }
                for (var step_s = 1u; step_s <= n_seats; step_s = step_s + 1u) {
                    let cand_s = (ron_seat + step_s) % n_seats;
                    if ((finished_mask & (1u << cand_s)) == 0u) {
                        cur_seat = cand_s;
                        break;
                    }
                }
                need_draw = true;
                continue;
            }

            for (var offset = 1u; offset < n_seats; offset = offset + 1u) {
                let resp = (cur_seat + offset) % n_seats;
                if ((finished_mask & (1u << resp)) != 0u) {
                    continue;
                }
                let hc = get_hand_count(&hands, resp, disc_t);
                if (hc == 3u && cur < stock_end && rule.quad_instant_stake > 0) {
                    add_hand_count(&hands, resp, disc_t, -3);
                    hand_totals[resp] = hand_totals[resp] - 3u;
                    gpu_money_transfer_edge(&money_bal, &money_cap, &money_delta, cur_seat, resp, rule.quad_instant_stake);
                    cur_seat = resp;
                    need_draw = true;
                    steps = steps + 1u;
                    claimed = true;
                    break;
                } else if (hc >= 2u && (rng_next(&rng) & 3u) == 0u) {
                    add_hand_count(&hands, resp, disc_t, -2);
                    hand_totals[resp] = hand_totals[resp] - 2u;
                    cur_seat = resp;
                    need_draw = false;
                    steps = steps + 1u;
                    claimed = true;
                    break;
                }
            }

            if (!claimed) {
                for (var step_s = 1u; step_s <= n_seats; step_s = step_s + 1u) {
                    let cand_s = (cur_seat + step_s) % n_seats;
                    if ((finished_mask & (1u << cand_s)) == 0u) {
                        cur_seat = cand_s;
                        break;
                    }
                }
                need_draw = true;
            }
        }
    }

    results[ep_idx] = GpuEpisodeResult(steps, winner_team, money_delta[0], mult);
}
