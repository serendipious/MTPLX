# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""CLI entry point: ``python -m tools.auto_opt``."""

from __future__ import annotations

import sys

from .loop import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
