"""Path bootstrap for lab scripts (imports jamshid_lab from ../src)."""

from __future__ import annotations

import sys
from pathlib import Path


def bootstrap() -> Path:
    src = Path(__file__).resolve().parent.parent / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    return src
