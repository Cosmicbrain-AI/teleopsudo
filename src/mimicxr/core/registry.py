"""Tiny plugin registry for robot and hand backends.

Backends register themselves by a string key so configs can select them by
name (e.g. `robot: unitree_g1`). This is what makes the stack brand-agnostic:
adding a new humanoid or a new hand means writing one backend class and
registering it, with no changes to the retarget/IK/session core.

Usage:

    from mimicxr.core.registry import register_robot, make_robot

    @register_robot("my_humanoid")
    class MyHumanoid(RobotInterface):
        ...

    robot = make_robot("my_humanoid", network_interface="eth0")
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

_ROBOTS: dict[str, Callable] = {}
_HANDS: dict[str, Callable] = {}

T = TypeVar("T")


def register_robot(key: str) -> Callable[[T], T]:
    def deco(cls: T) -> T:
        _ROBOTS[key] = cls
        return cls

    return deco


def register_hand(key: str) -> Callable[[T], T]:
    def deco(cls: T) -> T:
        _HANDS[key] = cls
        return cls

    return deco


def make_robot(key: str, **kwargs):
    if key not in _ROBOTS:
        raise KeyError(f"unknown robot '{key}'. Registered: {sorted(_ROBOTS)}")
    return _ROBOTS[key](**kwargs)


def make_hand(key: str, **kwargs):
    if key not in _HANDS:
        raise KeyError(f"unknown hand '{key}'. Registered: {sorted(_HANDS)}")
    return _HANDS[key](**kwargs)


def available_robots() -> list[str]:
    return sorted(_ROBOTS)


def available_hands() -> list[str]:
    return sorted(_HANDS)
