#!/usr/bin/env python3
"""Standalone CLI entrypoint for downloading ECI electoral rolls or restoring Dataverse datasets.

Usage examples:
    python scripts/download_eci_rolls.py list-parts --state S24 --ac 1 --roll 2026-sir-draft
    python scripts/download_eci_rolls.py direct --state S24 --ac 1 --parts 1-3 --out ./rolls
    python scripts/download_eci_rolls.py interactive --state S06 --ac 11 --district S0602 --publication S06-2024-GEN-FIR --lang GUJ --parts 1-3 --out ./rolls
    python scripts/download_eci_rolls.py restore-dataverse --doi doi:10.7910/DVN/R8MRHB --out ./ac001 --extract-tar
"""

from pathlib import Path
import sys

try:
    from unroll.download import main
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from unroll.download import main

if __name__ == "__main__":
    main()
