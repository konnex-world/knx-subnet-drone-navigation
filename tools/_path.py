"""Make the repo root importable for tools/ scripts and lower the process priority."""

from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def low_priority() -> None:
    """Be gentle with the workstation: idle priority on Windows, nice 19 elsewhere."""
    try:
        if os.name == "nt":
            import ctypes

            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x40)
        else:
            os.nice(19)
    except Exception:
        pass
