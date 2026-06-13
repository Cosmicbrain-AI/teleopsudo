"""Thin CycloneDDS helper shared by the Unitree robot and hand backends.

The Unitree stack speaks DDS (CycloneDDS) through `unitree_sdk2_python`. This
module centralises channel-factory initialisation so we do it exactly once per
process, regardless of how many publishers/subscribers (robot + two hands) we
spin up. Importing `unitree_sdk2py` is deferred so the rest of MimicXR loads on
a machine without the SDK.

This is intentionally tiny. The heavy lifting (message types, CRC) lives in the
backends that actually own a message schema.
"""

from __future__ import annotations

import threading

_init_lock = threading.Lock()
_initialised = False


def ensure_dds(domain_id: int = 0, network_interface: str | None = None) -> None:
    """Initialise the CycloneDDS channel factory once for the whole process.

    Safe to call from multiple backends; subsequent calls are no-ops. Raises a
    clear ImportError if the Unitree SDK is not installed.
    """
    global _initialised
    with _init_lock:
        if _initialised:
            return
        try:
            from unitree_sdk2py.core.channel import (  # type: ignore
                ChannelFactoryInitialize,
            )
        except Exception as e:  # pragma: no cover
            raise ImportError(
                "CycloneDDS transport needs unitree_sdk2_python. Install from "
                "https://github.com/unitreerobotics/unitree_sdk2_python"
            ) from e

        if network_interface:
            ChannelFactoryInitialize(domain_id, network_interface)
        else:
            ChannelFactoryInitialize(domain_id)
        _initialised = True


def is_initialised() -> bool:
    return _initialised
