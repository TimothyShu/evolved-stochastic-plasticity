"""tasks — gymnax-style: reset(key, cfg) -> (state, obs);
step(state, action, cfg) -> (state, obs, reward, done); max_return(cfg).
Optional trial interface (n_trials, horizon, events): see tasks/base.py."""

from types import ModuleType

from . import corridor, evidence, reflex
from .base import TrialEvents

_REGISTRY: dict[str, ModuleType] = {"reflex": reflex, "evidence": evidence,
                                   "corridor": corridor}


def get(name: str) -> ModuleType:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown task '{name}'; have {sorted(_REGISTRY)}") from None


def register(name: str, module: ModuleType) -> None:
    _REGISTRY[name] = module


def is_trial_task(module: ModuleType) -> bool:
    return all(hasattr(module, f) for f in ("n_trials", "horizon", "events"))


def horizon(cfg) -> int:
    """Env steps per lifetime: the task's own count for trial tasks, else cfg.task.horizon."""
    m = get(cfg.task.name)
    return int(m.horizon(cfg)) if is_trial_task(m) else cfg.task.horizon


__all__ = ["get", "register", "is_trial_task", "horizon", "TrialEvents"]
