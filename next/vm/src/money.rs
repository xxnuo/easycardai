//! First-Class `Money` Object (Chip, Score & Escrow Pot Ledger).
//!
//! Encapsulates all chip/point invariants inside a single deterministic primitive:
//! 1. `require(seat, min_amount)` — gates actions by current balance (e.g. min beans for Super Double).
//! 2. `ante_or_pot(seat_mask, amount, to_pot)` — deducts entry rake or deposits into shared pot.
//! 3. `scale_global` / `scale_seat` — multiplier scaling clamped by `mult_cap`.
//! 4. `transfer_matrix` — single-pass zero-sum bilateral & multi-party settlement enforcing:
//!    - Per-edge `max_payout` ceiling (单局封顶),
//!    - Payer solvency `balance >= 0` when `!allow_negative` (破产保护等比例分摊),
//!    - Payee own-money gain cap `gain <= entry_cap` when `cap_win_by_own_money` (防以小博大等比例分摊).

use serde::{Deserialize, Serialize};

use crate::ir::MAX_SEATS;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MoneyRuleSpec {
    /// Default starting money per seat when not overridden by room/snapshot balances.
    #[serde(default = "default_initial_balance")]
    pub initial_balance: i64,
    /// Entry fee / base ante deducted from every active seat at episode start.
    #[serde(default)]
    pub ante: i64,
    /// If `true`, deducted `ante` accumulates into `pot` (won at settlement); if `false`, burned as table rake.
    #[serde(default)]
    pub ante_to_pot: bool,
    /// `true` = pure tournament/score mode (balances may go negative);
    /// `false` = coin/bean room mode (`balance >= 0` enforced -> 破产保护).
    #[serde(default = "default_allow_negative")]
    pub allow_negative: bool,
    /// `true` = prevents winning more in a single settlement than the seat's post-ante `entry_cap` (防以小博大).
    #[serde(default)]
    pub cap_win_by_own_money: bool,
    /// Optional per-edge maximum payout ceiling (单局封顶).
    #[serde(default)]
    pub max_payout: Option<i64>,
    /// Maximum global multiplier ceiling.
    #[serde(default = "default_mult_cap")]
    pub mult_cap: i32,
}

fn default_initial_balance() -> i64 {
    1000
}
fn default_allow_negative() -> bool {
    true
}
fn default_mult_cap() -> i32 {
    64
}

impl Default for MoneyRuleSpec {
    fn default() -> Self {
        Self {
            initial_balance: 1000,
            ante: 0,
            ante_to_pot: false,
            allow_negative: true,
            cap_win_by_own_money: false,
            max_payout: None,
            mult_cap: 64,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MoneyLedger {
    pub num_seats: u8,
    pub balance: [i64; MAX_SEATS],
    pub entry_cap: [i64; MAX_SEATS],
    pub net_delta: [i64; MAX_SEATS],
    pub pot: i64,
    pub rake_collected: i64,
    pub global_mult: i32,
    pub seat_mult: [i32; MAX_SEATS],
}

impl MoneyLedger {
    pub const fn zeroed() -> Self {
        Self {
            num_seats: 0,
            balance: [0; MAX_SEATS],
            entry_cap: [0; MAX_SEATS],
            net_delta: [0; MAX_SEATS],
            pot: 0,
            rake_collected: 0,
            global_mult: 1,
            seat_mult: [1; MAX_SEATS],
        }
    }

    /// Initializes the `Money` object for `num_seats`, optionally accepting custom per-seat balances,
    /// and automatically processes opening `ante` if `spec.ante > 0`.
    pub fn init(spec: &MoneyRuleSpec, num_seats: u8, custom_balances: Option<&[i64]>) -> Self {
        let mut ledger = Self::zeroed();
        ledger.num_seats = num_seats;
        ledger.global_mult = 1;
        let n = (num_seats as usize).min(MAX_SEATS);

        for s in 0..n {
            let init_b = custom_balances
                .and_then(|arr| arr.get(s).copied())
                .unwrap_or(spec.initial_balance);
            ledger.balance[s] = if spec.allow_negative {
                init_b
            } else {
                init_b.max(0)
            };
            ledger.seat_mult[s] = 1;
        }

        if spec.ante > 0 {
            let mask = (1u16 << n) - 1;
            ledger.ante_or_pot(spec, mask, spec.ante, spec.ante_to_pot);
        }

        for s in 0..n {
            ledger.entry_cap[s] = ledger.balance[s].max(0);
        }
        ledger
    }

    /// Operation 1: `Money.require(seat, min_amount)` — checks whether `seat` has enough balance.
    #[inline(always)]
    pub fn require(&self, seat: u8, min_amount: i64) -> bool {
        if min_amount <= 0 {
            return true;
        }
        self.balance[seat as usize] >= min_amount
    }

    /// Operation 2: `Money.ante_or_pot` — deducts `amount` from every seat in `seat_mask`,
    /// routing either into shared `pot` or burned `rake_collected`.
    pub fn ante_or_pot(
        &mut self,
        spec: &MoneyRuleSpec,
        seat_mask: u16,
        amount: i64,
        to_pot: bool,
    ) {
        if amount <= 0 {
            return;
        }
        let n = (self.num_seats as usize).min(MAX_SEATS);
        for s in 0..n {
            if (seat_mask & (1u16 << s)) == 0 {
                continue;
            }
            let paid = if spec.allow_negative {
                amount
            } else {
                amount.min(self.balance[s].max(0))
            };
            self.balance[s] -= paid;
            self.net_delta[s] -= paid;
            if to_pot {
                self.pot += paid;
            } else {
                self.rake_collected += paid;
            }
        }
    }

    /// Operation 3a: `Money.scale_global(factor)` — scales global multiplier up to `spec.mult_cap`.
    #[inline(always)]
    pub fn scale_global(&mut self, spec: &MoneyRuleSpec, factor: i32) {
        if factor <= 1 {
            return;
        }
        let cap = spec.mult_cap.max(1);
        self.global_mult = self.global_mult.saturating_mul(factor).min(cap);
    }

    /// Operation 3b: `Money.scale_seat(seat, factor)` — scales individual seat multiplier.
    #[inline(always)]
    pub fn scale_seat(&mut self, seat: u8, factor: i32) {
        if factor <= 1 || (seat as usize) >= MAX_SEATS {
            return;
        }
        self.seat_mult[seat as usize] = self.seat_mult[seat as usize].saturating_mul(factor);
    }

    /// Convenience single-edge transfer `payer -> payee` (e.g. instant Gang or Ron single-discarder).
    pub fn transfer_single(
        &mut self,
        spec: &MoneyRuleSpec,
        payer: u8,
        payee: u8,
        raw_amount: i64,
    ) {
        if raw_amount <= 0 || payer == payee {
            return;
        }
        let mut mat = [[0i64; MAX_SEATS]; MAX_SEATS];
        mat[payer as usize][payee as usize] = raw_amount;
        self.transfer_matrix(spec, &mat);
    }

    /// Operation 4: `Money.transfer_matrix` — universal single-pass bilateral & multi-party settlement.
    /// Guarantees:
    /// - `actual[i][j] <= spec.max_payout` (单局封顶)
    /// - If `!spec.allow_negative`: `sum_j actual[i][j] <= balance[i]` (破产保护等比例分摊)
    /// - If `spec.cap_win_by_own_money`: `sum_i actual[i][j] <= entry_cap[j]` (防以小博大等比例分摊)
    /// - Strict zero-sum conservation across all seats: `sum_{i,j} (-actual + actual) == 0`.
    pub fn transfer_matrix(
        &mut self,
        spec: &MoneyRuleSpec,
        raw_owed: &[[i64; MAX_SEATS]; MAX_SEATS],
    ) {
        let n = (self.num_seats as usize).min(MAX_SEATS);
        let mut d = [[0i64; MAX_SEATS]; MAX_SEATS];

        // Step A: Non-negative & per-edge max_payout clamp
        for i in 0..n {
            for j in 0..n {
                if i == j {
                    continue;
                }
                let mut val = raw_owed[i][j].max(0);
                if let Some(cap) = spec.max_payout {
                    val = val.min(cap.max(0));
                }
                d[i][j] = val;
            }
        }

        // Step B: Payer Solvency Protection (破产保护: total outflow of payer i <= balance[i])
        if !spec.allow_negative {
            for i in 0..n {
                let out_sum: i64 = d[i][..n].iter().sum();
                let avail = self.balance[i].max(0);
                if out_sum > avail {
                    if avail == 0 {
                        d[i] = [0; MAX_SEATS];
                    } else {
                        let mut allocated = 0i64;
                        let mut best_j = 0usize;
                        let mut best_rem = -1i128;
                        for j in 0..n {
                            if d[i][j] > 0 {
                                let num = (d[i][j] as i128) * (avail as i128);
                                let scaled = (num / (out_sum as i128)) as i64;
                                let rem = num % (out_sum as i128);
                                d[i][j] = scaled;
                                allocated += scaled;
                                if rem > best_rem {
                                    best_rem = rem;
                                    best_j = j;
                                }
                            }
                        }
                        let leftover = avail - allocated;
                        if leftover > 0 && best_rem >= 0 {
                            d[i][best_j] += leftover;
                        }
                    }
                }
            }
        }

        // Step C: Payee Anti-Arbitrage Protection (防以小博大: total inflow to payee j <= entry_cap[j])
        // Notice: Step C only reduces `d[i][j]`, so Step B's payer solvency is NEVER violated!
        if spec.cap_win_by_own_money {
            for j in 0..n {
                let mut in_sum = 0i64;
                for row in d.iter().take(n) {
                    in_sum += row[j];
                }
                let win_cap = self.entry_cap[j].max(0);
                if in_sum > win_cap {
                    if win_cap == 0 {
                        for row in d.iter_mut().take(n) {
                            row[j] = 0;
                        }
                    } else {
                        let mut allocated = 0i64;
                        let mut best_i = 0usize;
                        let mut best_rem = -1i128;
                        for (i, row) in d.iter_mut().enumerate().take(n) {
                            if row[j] > 0 {
                                let num = (row[j] as i128) * (win_cap as i128);
                                let scaled = (num / (in_sum as i128)) as i64;
                                let rem = num % (in_sum as i128);
                                row[j] = scaled;
                                allocated += scaled;
                                if rem > best_rem {
                                    best_rem = rem;
                                    best_i = i;
                                }
                            }
                        }
                        let leftover = win_cap - allocated;
                        if leftover > 0 && best_rem >= 0 {
                            d[best_i][j] += leftover;
                        }
                    }
                }
            }
        }

        // Step D: Commit zero-sum transfers
        for (i, row) in d.iter().enumerate().take(n) {
            for (j, &amt) in row.iter().enumerate().take(n) {
                if amt > 0 {
                    self.balance[i] -= amt;
                    self.net_delta[i] -= amt;
                    self.balance[j] += amt;
                    self.net_delta[j] += amt;
                }
            }
        }
    }

    /// Awards any accumulated `pot` (e.g. ante pot or Riichi sticks) equally among `winner_mask`.
    pub fn award_pot(&mut self, winner_mask: u16) {
        if self.pot <= 0 || winner_mask == 0 {
            return;
        }
        let n = (self.num_seats as usize).min(MAX_SEATS);
        let mask = winner_mask & ((1u16 << n) - 1);
        let winners = mask.count_ones() as i64;
        if winners == 0 {
            return;
        }
        let share = self.pot / winners;
        let mut rem = self.pot % winners;
        for s in 0..n {
            if (mask & (1u16 << s)) != 0 {
                let extra = if rem > 0 {
                    rem -= 1;
                    1
                } else {
                    0
                };
                let gain = share + extra;
                self.balance[s] += gain;
                self.net_delta[s] += gain;
            }
        }
        self.pot = 0;
    }
}
