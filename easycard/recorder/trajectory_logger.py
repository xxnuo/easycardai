"""Real-world gameplay trajectory recorder outputting JSONL episodes for self-play + human loop training."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import uuid

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRAJECTORY_FILE = REPO_ROOT / "data" / "real_trajectories" / "hlddz_episodes.jsonl"


@dataclass
class MoveEvent:
    step: int
    seat: str                  # "landlord" | "landlord_down" | "landlord_up"
    actor: str                 # "self_agent" | "self_human" | "opponent"
    cards: str                 # Canonical cards (e.g. "AKQJT") or "" for Pass
    my_hand_before: str
    predicted_score: float | None = None
    top_candidates: list[tuple[str, float]] = field(default_factory=list)
    timestamp: float = 0.0


@dataclass
class EpisodeTrajectory:
    episode_id: str
    started_at: str
    platform: str
    surface_title: str
    run_mode: str              # "auto" | "assist"
    agent_name: str
    game_mode: str = "hlddz_classic"
    my_position: str = ""
    initial_hand: str = ""
    bottom_cards: str = ""
    bid_events: list[dict] = field(default_factory=list)
    double_level: int = 0
    moves: list[MoveEvent] = field(default_factory=list)
    token_stream: list[str] = field(default_factory=list)
    outcome: str = "unknown"   # "win" | "lose" | "incomplete"
    finished_at: str = ""


class TrajectoryRecorder:
    """Appends completed real-game episodes to a JSONL file ready for TinyLM / DMC replay mixing."""

    def __init__(self, output_jsonl: str | Path = DEFAULT_TRAJECTORY_FILE) -> None:
        self.output_jsonl = Path(output_jsonl)
        self.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
        self.current: EpisodeTrajectory | None = None

    def begin_episode(
        self,
        platform: str,
        surface_title: str,
        run_mode: str,
        agent_name: str,
        game_mode: str = "hlddz_classic",
    ) -> str:
        ep_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
        self.current = EpisodeTrajectory(
            episode_id=ep_id,
            started_at=datetime.now(timezone.utc).isoformat(),
            platform=platform,
            surface_title=surface_title,
            run_mode=run_mode,
            agent_name=agent_name,
            game_mode=game_mode,
            token_stream=[f"<MODE:{game_mode.upper()}>"],
        )
        return ep_id

    def log_bid(self, action_type: str, hand_cards: str, decision: bool, score: float) -> None:
        if self.current is None:
            return
        self.current.bid_events.append(
            {"type": action_type, "hand": hand_cards, "decision": decision, "score": round(score, 4)}
        )
        self.current.token_stream.append(f"<BID:{action_type}:{1 if decision else 0}>")

    def log_round_init(
        self,
        my_position: str,
        initial_hand: str,
        bottom_cards: str,
        double_level: int = 0,
    ) -> None:
        if self.current is None:
            return
        self.current.my_position = my_position
        self.current.initial_hand = initial_hand
        self.current.bottom_cards = bottom_cards
        self.current.double_level = double_level
        self.current.token_stream.extend(
            [
                f"<MY_SEAT:{my_position.upper()}>",
                f"<BOTTOM:{bottom_cards or 'UNK'}>",
                f"<DOUBLE:{double_level}>",
            ]
        )

    def log_move(
        self,
        seat: str,
        actor: str,
        cards: str,
        my_hand_before: str,
        predicted_score: float | None = None,
        top_candidates: list[tuple[str, float]] | None = None,
        timestamp: float = 0.0,
    ) -> None:
        if self.current is None:
            return
        step = len(self.current.moves)
        ev = MoveEvent(
            step=step,
            seat=seat,
            actor=actor,
            cards=cards,
            my_hand_before=my_hand_before,
            predicted_score=round(predicted_score, 4) if predicted_score is not None else None,
            top_candidates=[(c, round(s, 4)) for c, s in (top_candidates or [])],
            timestamp=timestamp,
        )
        self.current.moves.append(ev)
        short_seat = {"landlord": "L", "landlord_down": "D", "landlord_up": "U"}.get(seat, seat)
        self.current.token_stream.append(f"{short_seat}:{cards if cards else 'PASS'}")

    def finish_episode(self, outcome: str = "unknown") -> Path | None:
        if self.current is None:
            return None
        ep = self.current
        self.current = None
        if not ep.moves and not ep.bid_events:
            return None
        ep.outcome = outcome
        ep.finished_at = datetime.now(timezone.utc).isoformat()
        ep.token_stream.append(f"<OUTCOME:{outcome.upper()}>")
        with self.output_jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(ep), ensure_ascii=False) + "\n")
        return self.output_jsonl
