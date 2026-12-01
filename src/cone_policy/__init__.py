# Copyright (c) 2026 Paul N. Beuchat. SPDX-License-Identifier: MIT
"""Portable cone-driving policy. Parameter-only consumers can import without SciPy."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .session import Capture, PolicySession, SessionResult

__all__ = ["Capture", "PolicySession", "SessionResult"]


def __getattr__(name):
    if name in __all__:
        from . import session
        return getattr(session, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
