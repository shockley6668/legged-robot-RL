"""Common specification for registered RL algorithms."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class AlgoSpec:
    name: str
    description: str
    backend: str
    obs_dim: int
    act_dim: int
    default_iters: int
    default_experiment: str
    runner: Callable[[Any, list[str]], None]
