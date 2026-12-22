"""LeRobot-style algorithm registry for SZTU_FSR213Humanoid."""

from __future__ import annotations

from typing import Callable

from .algos.base import AlgoSpec

_REGISTRY: dict[str, AlgoSpec] = {}
_DISCOVERED = False


def register_algo(
    name: str,
    *,
    description: str,
    backend: str,
    obs_dim: int,
    act_dim: int,
    default_iters: int,
    default_experiment: str,
) -> Callable[[Callable], Callable]:
    """Decorator registering a runnable training algorithm under ``name``."""

    def decorator(fn: Callable) -> Callable:
        if name in _REGISTRY:
            raise ValueError(f"Algorithm {name!r} is already registered.")
        _REGISTRY[name] = AlgoSpec(
            name=name,
            description=description,
            backend=backend,
            obs_dim=obs_dim,
            act_dim=act_dim,
            default_iters=default_iters,
            default_experiment=default_experiment,
            runner=fn,
        )
        return fn

    return decorator


def _discover() -> None:
    global _DISCOVERED
    if _DISCOVERED:
        return
    # Import algorithm modules so their @register_algo decorators execute without loading Isaac Sim.
    from .algos import crouch_stand, nablapo, openduck_ik, rsl_rl_ppo, supermimic  # noqa: F401

    _DISCOVERED = True


def list_algos() -> dict[str, AlgoSpec]:
    _discover()
    return dict(_REGISTRY)


def get_algo(name: str) -> AlgoSpec:
    _discover()
    if name not in _REGISTRY:
        choices = ", ".join(sorted(_REGISTRY))
        raise KeyError(f"Unknown algorithm {name!r}. Available: {choices}")
    return _REGISTRY[name]
