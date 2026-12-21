"""Agent registry and factory."""

from __future__ import annotations

from pathlib import Path

from .base import BaseCardAgent, BidDecision, DoubleDecision, PlayDecision
from .custom_tinylm_hook import TinyLMCardAgent
from .douzero_resnet_agent import DouZeroResNetAgent


def create_agent(
    agent_name: str = "douzero_resnet",
    checkpoint_path: str | Path | None = None,
    device: str = "cpu",
) -> BaseCardAgent:
    key = agent_name.strip().lower()
    if key in ("douzero_resnet", "resnet", "douzero"):
        return DouZeroResNetAgent(device=device)
    if key in ("tinylm", "fabledan", "danlm"):
        if not checkpoint_path:
            raise ValueError("--checkpoint is required when --agent=tinylm")
        return TinyLMCardAgent(checkpoint_path=checkpoint_path)
    raise ValueError(f"Unknown agent {agent_name!r}. Supported: 'douzero_resnet', 'tinylm'")


__all__ = [
    "BaseCardAgent",
    "BidDecision",
    "DouZeroResNetAgent",
    "DoubleDecision",
    "PlayDecision",
    "TinyLMCardAgent",
    "create_agent",
]
