"""Pretrained DouZero-ResNet + BidModel adapter backed by `thirdparty/DouZero_For_HLDDZ_FullAuto`."""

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
    cards_to_env_list,
    env_list_to_cards,
    sort_cards_high_to_low,
)
from .base import BaseCardAgent, BidDecision, DoubleDecision, PlayDecision

REPO_ROOT = Path(__file__).resolve().parents[2]
HLDDZ_AUTO_DIR = REPO_ROOT / "thirdparty" / "DouZero_For_HLDDZ_FullAuto"


def _cards_to_onehot60(cards: str) -> torch.Tensor:
    mat = torch.zeros((4, 15), dtype=torch.float32)
    counts = Counter(cards)
    for ch, cnt in counts.items():
        idx = CARD_RANK_INDEX[ch]
        mat[: min(cnt, 4), idx] = 1.0
    return mat.flatten()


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

    # Default calibrated thresholds from DouZero_For_HLDDZ_FullAuto/data.json
    BID_THRESHOLDS = (0.20, 0.40, 0.50)  # (叫地主, 叫后被抢再一抢, 未叫跟抢)
    LANDLORD_DOUBLE_THRESHOLDS = ((0.50, 0.40), (0.60, 0.50))  # ((非抢超加, 非抢加倍), (抢来超加, 抢来加倍))
    FARMER_DOUBLE_THRESHOLDS = (1.20, 1.00)  # (农民超加, 农民加倍)
    MINGPAI_THRESHOLD = 1.50

    def __init__(self, auto_repo_dir: str | Path = HLDDZ_AUTO_DIR, device: str = "cpu") -> None:
        self.repo_dir = Path(auto_repo_dir)
        if not self.repo_dir.is_dir():
            raise FileNotFoundError(f"Missing DouZero_For_HLDDZ_FullAuto submodule at {self.repo_dir}")

        if str(self.repo_dir) not in sys.path:
            sys.path.insert(0, str(self.repo_dir))

        from douzero.dmc.models import model_dict_resnet
        from douzero.env.env import get_obs
        from douzero.env.game import GameEnv

        self._GameEnv = GameEnv
        self._get_obs = get_obs
        self.device = torch.device(device)

        # 1. Load bidding & pre-round evaluation networks
        weights_dir = self.repo_dir / "weights"
        self.bid_net = self._load_score_net(weights_dir / "bid_weights.pkl")
        self.farmer_net = self._load_score_net(weights_dir / "farmer_weights.pkl")
        self.farmer_up_net = self._load_score_net(weights_dir / "landlord_up_weights.pkl")

        # 2. Load 3-seat ResNet play networks once into memory (fast ~2ms inference)
        resnet_dir = self.repo_dir / "baselines" / "resnet"
        self.play_models: dict[str, nn.Module] = {}
        for pos in ("landlord", "landlord_up", "landlord_down"):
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
        bid_score = self._eval_hand_net(self.bid_net, hand_cards)
        farmer_score = self._eval_hand_net(self.farmer_net, hand_cards)
        if not is_steal:
            thresh = self.BID_THRESHOLDS[0]
            should = bid_score > thresh
            reason = f"叫牌分 {bid_score:.3f} {'>' if should else '<='} 阈值 {thresh:.2f}"
        else:
            idx = 1 if already_bid_once else 2
            thresh = self.BID_THRESHOLDS[idx]
            should = bid_score > thresh
            reason = f"抢地主分 {bid_score:.3f} {'>' if should else '<='} 阈值 {thresh:.2f}"
        return BidDecision(
            should_bid=should,
            bid_score=bid_score,
            farmer_score=farmer_score,
            reason=reason,
        )

    def _estimate_landlord_opening_score(self, hand_20: str, bottom_3: str) -> float:
        """Evaluate landlord's 20-card hand using the ResNet landlord Q-network."""
        temp_agent = _BoundResNetPlayer(self.play_models["landlord"], self._get_obs, self.device)
        env = self._GameEnv(["landlord", temp_agent])
        my_env = cards_to_env_list(hand_20)
        bot_env = cards_to_env_list(bottom_3) if len(bottom_3) == 3 else my_env[:3]
        rem = list(ALL_ENV_CARDS)
        for v in my_env:
            if v in rem:
                rem.remove(v)
        data = {
            "three_landlord_cards": bot_env,
            "landlord": my_env,
            "landlord_up": sorted(rem[:17]),
            "landlord_down": sorted(rem[17:34]),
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
        cards_sorted = sort_cards_high_to_low(hand_cards)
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
        if my_position not in ("landlord", "landlord_up", "landlord_down"):
            raise ValueError(f"Invalid DouDizhu seat: {my_position}")
        self.my_position = my_position
        my_env = cards_to_env_list(my_hand_cards)
        bot_env = cards_to_env_list(bottom_cards) if len(bottom_cards) == 3 else []

        rem = list(ALL_ENV_CARDS)
        for v in my_env:
            if v in rem:
                rem.remove(v)

        seats = ["landlord_up", "landlord", "landlord_down"]
        pos_idx = seats.index(my_position)
        other_1 = seats[(pos_idx + 1) % 3]
        other_2 = seats[(pos_idx + 2) % 3]
        len_1 = 20 if other_1 == "landlord" else 17

        data = {
            "three_landlord_cards": bot_env,
            my_position: my_env,
            other_1: sorted(rem[:len_1]),
            other_2: sorted(rem[len_1:]),
        }
        bound_player = _BoundResNetPlayer(self.play_models[my_position], self._get_obs, self.device)
        self.env = self._GameEnv([my_position, bound_player])
        self.env.card_play_init(data)
        self._bound_player = bound_player

    def record_move(self, seat_position: str, played_cards: str) -> None:
        if self.env is None or self.env.game_over:
            return
        move_env = cards_to_env_list(played_cards) if played_cards else []
        # Ensure opponent pool inside GameEnv contains `move_env` (DouZero pools remaining unseen cards across the 2 opponents)
        acting = self.env.acting_player_position
        if acting != self.my_position and move_env:
            self._rebalance_unseen_cards_for_move(acting, move_env)
        self.env.step(self.my_position, move_env)

    def _rebalance_unseen_cards_for_move(self, acting_opp: str, move_env: list[int]) -> None:
        """DouZero splits unseen cards arbitrarily between the 2 opponents at init; move needed cards into `acting_opp`."""
        other_opps = [
            p for p in ("landlord", "landlord_down", "landlord_up")
            if p != self.my_position and p != acting_opp
        ]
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
                if card_val in partner_hand:
                    partner_hand.remove(card_val)
                    acting_hand.append(card_val)
                else:
                    # Tolerate rare 1-card vision miss by injecting card so GameEnv doesn't crash mid-round
                    acting_hand.append(card_val)
        acting_hand.sort()
        partner_hand.sort()

    def decide_play(self) -> PlayDecision:
        if self.env is None or self.env.game_over:
            return PlayDecision(cards="", score=0.0, top_candidates=[])
        infoset = self.env.game_infoset
        best_action, best_q, action_list = self._bound_player.act(infoset)
        scale = 8.0  # ResNet ADP scaling convention from DouZero_For_HLDDZ_FullAuto
        scored = sorted(
            [(env_list_to_cards(act, high_to_low=True), float(np.asarray(val).item()) * scale) for act, val in action_list],
            key=lambda x: -x[1],
        )
        best_str = env_list_to_cards(best_action, high_to_low=True)
        return PlayDecision(
            cards=best_str,
            score=float(np.asarray(best_q).item()) * scale,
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
