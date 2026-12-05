#!/usr/bin/env python3
"""CLI: OCR a PDF with Mathpix. Run from backend/: python scripts/run_ocr.py <pdf>"""

from __future__ import annotations

import sys
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.ocr.mathpix import main

if __name__ == "__main__":
    raise SystemExit(main())
