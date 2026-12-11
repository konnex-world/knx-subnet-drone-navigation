"""Make `template.navsim` importable from a plain checkout (no bittensor installed).

`template/__init__.py` imports the whole bittensor stack; navsim itself is pure Python. When
bittensor is missing we register `template` as a bare package so only its subpackages load.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if "template" not in sys.modules and importlib.util.find_spec("bittensor") is None:
    pkg = types.ModuleType("template")
    pkg.__path__ = [os.path.join(ROOT, "template")]  # type: ignore[attr-defined]
    sys.modules["template"] = pkg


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
