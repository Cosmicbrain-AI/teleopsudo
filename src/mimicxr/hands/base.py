"""Dexterous hand backend interface.

A hand backend consumes a normalised `HandTarget` (dof in [0, 1], 0=open,
1=closed) and drives a specific hand. The retargeting layer never knows which
hand is attached -- this is what makes MimicXR brand-agnostic. To add a hand,
implement this interface and add a config in `configs/hands/`. See
docs/ADDING_A_HAND.md.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ..core.types import HandTarget


class HandInterface(ABC):
    name: str
    n_dof: int
    dof_names: list[str]

    @abstractmethod
    def connect(self) -> None: ...

    @abstractmethod
    def disconnect(self) -> None: ...

    @abstractmethod
    def send(self, target: HandTarget) -> None: ...

    def read(self) -> np.ndarray | None:
        """Current normalised DoF state, if the hand reports it."""
        return None
