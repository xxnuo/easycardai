"""Pretrained DouZero-ResNet + BidModel adapter backed by `thirdparty/DouZero_For_HLDDZ_FullAuto`.

Supports both sequential turn stepping AND arbitrary mid-game / post-human-takeover screen synchronization.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from easycard.cards import (
    ALL_ENV_CARDS,
    CARD_RANK_INDEX,
    STANDARD_DECK_COUNTS,
    cards_to_env_list,
    env_list_to_cards,
    sort_cards_high_to_low,
)
from .base import BaseCardAgent, BidDecision, DoubleDecision, PlayDecision

REPO_ROOT = Path(__file__).resolve().parents[2]
HLDDZ_AUTO_DIR = REPO_ROOT / "thirdparty" / "DouZero_For_HLDDZ_FullAuto"
SEAT_CYCLE: tuple[str, ...] = ("landlord", "landlord_down", "landlord_up")


def _cards_to_onehot60(cards: str) -> torch.Tensor:
    mat = torch.zeros((4, 15), dtype=torch.float32)
    counts = Counter(cards)
    for ch, cnt in counts.items():
        if ch in CARD_RANK_INDEX:
            idx = CARD_RANK_INDEX[ch]
            mat[: min(cnt, 4), idx] = 1.0
    return mat.flatten()


def _sanitize_deck_subset(cards: str) -> str:
    """Clamp per-rank counts to a valid single 54-card deck."""
    counts = Counter(cards)
    out: list[str] = []
    for ch, limit in STANDARD_DECK_COUNTS.items():
        c = min(counts.get(ch, 0), limit)
        if c > 0:
            out.append(ch * c)
    return sort_cards_high_to_low("".join(out))


class _ConvMlpScoreNet(nn.Module):
    """Exact architecture used by `BidModel.Net2` and `FarmerModel.Net` in DouZero_For_HLDDZ_FullAuto."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(1, 16, kernel_size=(3,), padding=1)
        self.dense1 = nn.Linear(1020, 1024)
        self.dense2 = nn.Linear(1024, 512)
        self.dense3 = nn.Linear(512, 256)
        self.dense4 = nn.Linear(256, 128)
        self.dense5 = nn.Linear(128, 1)

    def forward(self, xi: torch.Tensor) -> torch.Tensor:
        x = xi.unsqueeze(1)
        x = F.leaky_relu(self.conv1(x))
        x = x.flatten(1, 2)
        x = torch.cat((x, xi), dim=1)
        x = F.leaky_relu(self.dense1(x))
        x = F.leaky_relu(self.dense2(x))
        x = F.leaky_relu(self.dense3(x))
        x = F.leaky_relu(self.dense4(x))
        return self.dense5(x)


def _safe_torch_load(path: Path) -> dict:
    try:
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location="cpu")


class DouZeroResNetAgent(BaseCardAgent):
    """Ready-to-play agent combining pretrained BidModel/FarmerModel + DouZero-ResNet play weights."""

    name = "douzero_resnet"

    # Balanced high-winrate bidding thresholds (requires BOTH absolute strength AND Landlord EV >= Farmer EV)
    BID_THRESHOLDS = (0.55, 0.72, 0.85)  # (叫地主, 叫后被抢再抢, 未叫跟抢)
    BID_VS_FARMER_MARGINS = (-0.02, 0.05, 0.08)  # Minimum (bid_score - farmer_score) advantage required
    LANDLORD_DOUBLE_THRESHOLDS = ((0.55, 0.42), (0.65, 0.52))
    FARMER_DOUBLE_THRESHOLDS = (1.25, 1.05)
    MINGPAI_THRESHOLD = 1.60

    def __init__(self, auto_repo_dir: str | Path = HLDDZ_AUTO_DIR, device: str = "cpu") -> None:
        self.repo_dir = Path(auto_repo_dir)
        if not self.repo_dir.is_dir():
            raise FileNotFoundError(f"Missing DouZero_For_HLDDZ_FullAuto submodule at {self.repo_dir}")

        if str(self.repo_dir) not in sys.path:
            sys.path.insert(0, str(self.repo_dir))

        from douzero.dmc.models import model_dict_resnet
        from douzero.env import move_detector as md
        from douzero.env.env import get_obs
        from douzero.env.game import GameEnv, bombs

        self._GameEnv = GameEnv
        self._get_obs = get_obs
        self._md = md
        self._bombs = bombs
        self.device = torch.device(device)

        weights_dir = self.repo_dir / "weights"
        self.bid_net = self._load_score_net(weights_dir / "bid_weights.pkl")
        self.farmer_net = self._load_score_net(weights_dir / "farmer_weights.pkl")
        self.farmer_up_net = self._load_score_net(weights_dir / "landlord_up_weights.pkl")

        resnet_dir = self.repo_dir / "baselines" / "resnet"
        self.play_models: dict[str, nn.Module] = {}
        for pos in SEAT_CYCLE:
            ckpt = resnet_dir / f"resnet_{pos}.ckpt"
            net = model_dict_resnet[pos]()
            sd = net.state_dict()
            pretrained = _safe_torch_load(ckpt)
            sd.update({k: v for k, v in pretrained.items() if k in sd})
            net.load_state_dict(sd)
            net.to(self.device)
            net.eval()
            self.play_models[pos] = net

        self.my_position: str = "landlord"
        self.env = None
        self._bound_player: _BoundResNetPlayer | None = None

    def _load_score_net(self, path: Path) -> _ConvMlpScoreNet:
        net = _ConvMlpScoreNet()
        if path.is_file():
            net.load_state_dict(_safe_torch_load(path))
        net.to(self.device)
        net.eval()
        return net

    @torch.no_grad()
    def _eval_hand_net(self, net: _ConvMlpScoreNet, cards: str) -> float:
        x = _cards_to_onehot60(cards).unsqueeze(0).to(self.device)
        return float(net(x).squeeze().item())

    def decide_bid(
        self,
        hand_cards: str,
        is_steal: bool = False,
        already_bid_once: bool = False,
    ) -> BidDecision:
        clean_hand = _sanitize_deck_subset(hand_cards)
        bid_score = self._eval_hand_net(self.bid_net, clean_hand)
        farmer_score = self._eval_hand_net(self.farmer_net, clean_hand)
        advantage = bid_score - farmer_score

        # Count top control cards (D, X, 2) to prevent calling Landlord with zero hard controls on scattered hands
        ctrl_weight = (
            2.0 * clean_hand.count("D")
            + 1.6 * clean_hand.count("X")
            + 1.0 * clean_hand.count("2")
            + 0.35 * clean_hand.count("A")
        )

        if not is_steal:
            thresh = self.BID_THRESHOLDS[0]
            min_adv = self.BID_VS_FARMER_MARGINS[0]
            should = (bid_score >= thresh and advantage >= min_adv and ctrl_weight >= 2.2) or (bid_score >= 1.45)
            reason = (
                f"地主分 {bid_score:+.2f} vs 农民分 {farmer_score:+.2f} "
                f"(差值 {advantage:+.2f} {'>=' if advantage >= min_adv else '<'} {min_adv:+.2f}, 控牌 {ctrl_weight:.1f})"
            )
        else:
            idx = 1 if already_bid_once else 2
            thresh = self.BID_THRESHOLDS[idx]
            min_adv = self.BID_VS_FARMER_MARGINS[idx]
            should = (bid_score >= thresh and advantage >= min_adv and ctrl_weight >= 2.8) or (bid_score >= 1.65)
            reason = (
                f"抢地主分 {bid_score:+.2f} vs 农民分 {farmer_score:+.2f} "
                f"(差值 {advantage:+.2f} {'>=' if advantage >= min_adv else '<'} {min_adv:+.2f}, 控牌 {ctrl_weight:.1f})"
            )

        if should and bid_score >= 1.25 and advantage >= 0.15:
            score_lvl = 3
        elif should and bid_score >= 0.85:
            score_lvl = 2
        elif should:
            score_lvl = 1
        else:
            score_lvl = 0

        return BidDecision(
            should_bid=should,
            bid_score=bid_score,
            farmer_score=farmer_score,
            recommended_score_level=score_lvl,
            reason=reason,
        )

    def _estimate_landlord_opening_score(self, hand_20: str, bottom_3: str) -> float:
        temp_agent = _BoundResNetPlayer(self.play_models["landlord"], self._get_obs, self.device)
        env = self._GameEnv(["landlord", temp_agent])
        my_env = cards_to_env_list(_sanitize_deck_subset(hand_20))
        bot_env = cards_to_env_list(_sanitize_deck_subset(bottom_3)) if len(bottom_3) == 3 else my_env[:3]
        rem = list(ALL_ENV_CARDS)
        for v in my_env:
            if v in rem:
                rem.remove(v)
        other_pool = rem if len(rem) >= 34 else (rem + [3] * (34 - len(rem)))
        data = {
            "three_landlord_cards": bot_env,
            "landlord": my_env,
            "landlord_up": sorted(other_pool[:17]),
            "landlord_down": sorted(other_pool[17:34]),
        }
        env.card_play_init(data)
        info = env.game_infoset
        _, best_q, _ = temp_agent.act(info)
        return float(best_q) * 8.0

    def decide_double(
        self,
        hand_cards: str,
        bottom_cards: str,
        my_position: str,
        was_stolen: bool = False,
    ) -> DoubleDecision:
        cards_sorted = _sanitize_deck_subset(hand_cards)
        if my_position == "landlord" and len(cards_sorted) == 20:
            score = self._estimate_landlord_opening_score(cards_sorted, bottom_cards)
            super_t, double_t = self.LANDLORD_DOUBLE_THRESHOLDS[1 if was_stolen else 0]
        else:
            score = self._eval_hand_net(self.farmer_up_net, cards_sorted)
            super_t, double_t = self.FARMER_DOUBLE_THRESHOLDS

        strong_controls = any(p in cards_sorted for p in ("DX", "D2", "X22", "222A", "22AAA"))
        if score > super_t and strong_controls:
            level = 4
        elif score > double_t:
            level = 2
        else:
            level = 0
        mingpai = my_position == "landlord" and score > self.MINGPAI_THRESHOLD
        return DoubleDecision(
            level=level,
            predicted_score=score,
            should_mingpai=mingpai,
            reason=f"局前评分 {score:.3f} (超加>{super_t:.2f}, 加倍>{double_t:.2f})",
        )

    def init_round(
        self,
        my_position: str,
        my_hand_cards: str,
        bottom_cards: str,
    ) -> None:
        if my_position not in SEAT_CYCLE:
            raise ValueError(f"Invalid DouDizhu seat: {my_position}")
        self.my_position = my_position
        clean_hand = _sanitize_deck_subset(my_hand_cards)
        my_env = cards_to_env_list(clean_hand)
        bot_env = cards_to_env_list(_sanitize_deck_subset(bottom_cards)) if len(bottom_cards) == 3 else []

        rem = list(ALL_ENV_CARDS)
        for v in my_env:
            if v in rem:
                rem.remove(v)

        seats = ["landlord_up", "landlord", "landlord_down"]
        pos_idx = seats.index(my_position)
        other_1 = seats[(pos_idx + 1) % 3]
        other_2 = seats[(pos_idx + 2) % 3]
        max_1 = 20 if other_1 == "landlord" else 17
        max_2 = 20 if other_2 == "landlord" else 17
        len_1 = min(max_1, max(1, len(rem) - 1))
        part_1 = sorted(rem[:len_1])
        part_2 = sorted(rem[len_1 : len_1 + max_2]) or [3]

        data = {
            "three_landlord_cards": bot_env,
            my_position: my_env,
            other_1: part_1,
            other_2: part_2,
        }
        bound_player = _BoundResNetPlayer(self.play_models[my_position], self._get_obs, self.device)
        self.env = self._GameEnv([my_position, bound_player])
        self.env.card_play_init(data)
        self._bound_player = bound_player

    def sync_turn_state(
        self,
        my_position: str,
        my_hand_cards: str,
        bottom_cards: str = "",
        rival_move_cards: str = "",
        rival_seat: str | None = None,
        played_by_seat: dict[str, str] | None = None,
        action_history: list[tuple[str, str]] | None = None,
        cards_left_by_seat: dict[str, int] | None = None,
    ) -> bool:
        """Reconstruct a guaranteed-valid DouZero `GameEnv` directly at `my_position`'s turn from screen truth."""
        if my_position not in SEAT_CYCLE:
            my_position = "landlord_down"
        clean_hand = _sanitize_deck_subset(my_hand_cards)
        if not clean_hand:
            return False

        self.my_position = my_position
        my_env = cards_to_env_list(clean_hand)
        bot_env = cards_to_env_list(_sanitize_deck_subset(bottom_cards)) if len(bottom_cards) == 3 else []

        # Remaining cards available outside our current hand
        avail_counter = Counter(ALL_ENV_CARDS)
        for v in my_env:
            if avail_counter[v] > 0:
                avail_counter[v] -= 1

        # Sanitize played history per seat so total (my_hand + played) never exceeds 54-card deck
        played_env_map: dict[str, list[int]] = {s: [] for s in SEAT_CYCLE}
        if played_by_seat:
            for seat in SEAT_CYCLE:
                for v in cards_to_env_list(played_by_seat.get(seat, "")):
                    if avail_counter[v] > 0:
                        played_env_map[seat].append(v)
                        avail_counter[v] -= 1

        # Remaining unseen cards pool for the two opponents
        unseen_pool = sorted(avail_counter.elements())

        seat_after_me = SEAT_CYCLE[(SEAT_CYCLE.index(my_position) + 1) % 3]
        seat_before_me = SEAT_CYCLE[(SEAT_CYCLE.index(my_position) + 2) % 3]

        def _clamped_opp_len(seat: str) -> int:
            max_c = 20 if seat == "landlord" else 17
            if cards_left_by_seat and seat in cards_left_by_seat and cards_left_by_seat[seat] > 0:
                return max(1, min(max_c, int(cards_left_by_seat[seat])))
            est = max_c - len(played_env_map[seat])
            return max(1, min(max_c, est))

        n_after = _clamped_opp_len(seat_after_me)
        n_before = _clamped_opp_len(seat_before_me)

        # Allocate dummy opponent hands of exact length `n_after` and `n_before` (required by _get_one_hot_array!)
        padded_pool = list(unseen_pool)
        while len(padded_pool) < (n_after + n_before):
            padded_pool.append(3)
        opp_after_hand = sorted(padded_pool[:n_after])
        opp_before_hand = sorted(padded_pool[n_after : n_after + n_before])

        bound_player = _BoundResNetPlayer(self.play_models[my_position], self._get_obs, self.device)
        env = self._GameEnv([my_position, bound_player])
        env.info_sets[my_position].player_hand_cards = my_env
        env.info_sets[seat_after_me].player_hand_cards = opp_after_hand
        env.info_sets[seat_before_me].player_hand_cards = opp_before_hand
        env.three_landlord_cards = bot_env
        env.played_cards = played_env_map

        # Build historical action sequence whose tail strictly matches `rival_move_cards`
        seq: list[tuple[str, list[int]]] = []
        bomb_count = 0
        last_move_dict: dict[str, list[int]] = {s: [] for s in SEAT_CYCLE}
        last_pid = "landlord"

        if action_history:
            for s, c_str in action_history[-30:]:
                act_env = cards_to_env_list(_sanitize_deck_subset(c_str)) if c_str else []
                if act_env and self._md.get_move_type(act_env)["type"] == self._md.TYPE_15_WRONG:
                    continue
                seq.append((s, act_env))
                if act_env:
                    last_pid = s
                    last_move_dict[s] = list(act_env)
                    if act_env in self._bombs:
                        bomb_count += 1

        rival_valid = True
        if not rival_move_cards:
            # Free lead: ensure sequence is either empty or ends with two Passes so get_legal_card_play_actions -> free lead
            if seq:
                if len(seq) == 1 or seq[-1][1] != [] or seq[-2][1] != []:
                    seq.append((seat_after_me, []))
                    seq.append((seat_before_me, []))
        else:
            rival_env = cards_to_env_list(_sanitize_deck_subset(rival_move_cards))
            mtype = self._md.get_move_type(rival_env)["type"]
            if mtype == self._md.TYPE_15_WRONG:
                rival_valid = False
                # Treat unrecognizable partial OCR/YOLO rival move conservatively as free/pass check by caller
                if seq:
                    seq.append((seat_after_me, []))
                    seq.append((seat_before_me, []))
            else:
                r_seat = rival_seat if rival_seat in (seat_before_me, seat_after_me) else seat_before_me
                last_pid = r_seat
                last_move_dict[r_seat] = list(rival_env)
                if r_seat == seat_before_me:
                    if not seq or seq[-1][1] != rival_env:
                        seq.append((seat_before_me, rival_env))
                else:
                    # Right opponent played, then left opponent passed before our turn
                    if len(seq) < 2 or seq[-2][1] != rival_env or seq[-1][1] != []:
                        seq.append((seat_after_me, rival_env))
                        seq.append((seat_before_me, []))

        env.card_play_action_seq = seq
        env.bomb_num = min(14, bomb_count)
        env.last_move_dict = last_move_dict
        env.last_pid = last_pid
        env.acting_player_position = my_position
        env.game_infoset = env.get_infoset()

        self.env = env
        self._bound_player = bound_player
        return rival_valid

    def record_move(self, seat_position: str, played_cards: str) -> None:
        if self.env is None or self.env.game_over:
            return
        move_env = cards_to_env_list(_sanitize_deck_subset(played_cards)) if played_cards else []
        acting = self.env.acting_player_position
        if acting != self.my_position and move_env:
            self._rebalance_unseen_cards_for_move(acting, move_env)
        elif acting == self.my_position and move_env:
            # Guard against missing card in player_hand_cards if human clicked a slightly different move
            my_hand = self.env.info_sets[self.my_position].player_hand_cards
            for v in move_env:
                if v not in my_hand:
                    my_hand.append(v)
            my_hand.sort()
        self.env.step(self.my_position, move_env)

    def _rebalance_unseen_cards_for_move(self, acting_opp: str, move_env: list[int]) -> None:
        other_opps = [p for p in SEAT_CYCLE if p != self.my_position and p != acting_opp]
        if not other_opps:
            return
        partner_opp = other_opps[0]
        acting_hand: list[int] = self.env.info_sets[acting_opp].player_hand_cards
        partner_hand: list[int] = self.env.info_sets[partner_opp].player_hand_cards

        needed = Counter(move_env)
        have = Counter(acting_hand)
        for card_val, cnt in needed.items():
            missing = cnt - have[card_val]
            for _ in range(max(0, missing)):
                if card_val in partner_hand and len(partner_hand) > 1:
                    partner_hand.remove(card_val)
                    acting_hand.append(card_val)
                else:
                    acting_hand.append(card_val)
        # Ensure acting_hand stays >= 1 after GameEnv deletes len(move_env) cards unless opponent actually won
        acting_hand.sort()
        partner_hand.sort()

    def decide_play(self) -> PlayDecision:
        if self.env is None or self.env.game_over or self._bound_player is None:
            return PlayDecision(cards="", score=0.0, top_candidates=[])
        infoset = self.env.game_infoset
        if not infoset.legal_actions:
            return PlayDecision(cards="", score=0.0, top_candidates=[])
        if infoset.legal_actions == [[]]:
            return PlayDecision(cards="", score=0.0, top_candidates=[("", 0.0)])

        # Instant 1-move finish check: if playing our entire remaining hand at once is legal (excluding risky 4+2)
        full_hand_sorted = sorted(infoset.player_hand_cards)
        if full_hand_sorted in infoset.legal_actions:
            m_type = self._md.get_move_type(full_hand_sorted)["type"]
            if m_type not in (self._md.TYPE_13_4_2, self._md.TYPE_14_4_22):
                win_str = env_list_to_cards(full_hand_sorted, high_to_low=True)
                return PlayDecision(cards=win_str, score=99.0, top_candidates=[(win_str, 99.0)])

        best_action, best_q, action_list = self._bound_player.act(infoset)
        scale = 8.0
        ordered_raw = sorted(action_list, key=lambda x: -float(np.asarray(x[1]).item()))

        # Anti-suicidal-bomb guard from DouZero_For_HLDDZ_FullAuto: avoid bombing at negative expected value
        chosen_act, chosen_q = ordered_raw[0]
        if len(ordered_raw) >= 2 and chosen_act in self._bombs and float(chosen_q) < 0.0:
            chosen_act, chosen_q = ordered_raw[1]

        scored = [
            (env_list_to_cards(act, high_to_low=True), float(np.asarray(val).item()) * scale)
            for act, val in ordered_raw
        ]
        best_str = env_list_to_cards(chosen_act, high_to_low=True)
        return PlayDecision(
            cards=best_str,
            score=float(np.asarray(chosen_q).item()) * scale,
            top_candidates=scored[:5],
        )


class _BoundResNetPlayer:
    """Lightweight wrapper matching `GameEnv`'s agent interface using preloaded ResNet weights."""

    def __init__(self, model: nn.Module, get_obs_fn, device: torch.device) -> None:
        self.model = model
        self._get_obs = get_obs_fn
        self.device = device

    @torch.no_grad()
    def act(self, infoset):
        obs = self._get_obs(infoset, model_type="resnet")
        z_batch = torch.from_numpy(obs["z_batch"]).float().to(self.device)
        x_batch = torch.from_numpy(obs["x_batch"]).float().to(self.device)
        y_pred = self.model.forward(z_batch, x_batch, return_value=True)["values"]
        y_np = y_pred.detach().cpu().numpy().reshape(-1)
        best_idx = int(np.argmax(y_np))
        best_action = infoset.legal_actions[best_idx]
        best_q = float(y_np[best_idx])
        action_list = [(infoset.legal_actions[i], float(y_np[i])) for i in range(len(infoset.legal_actions))]
        return best_action, best_q, action_list
