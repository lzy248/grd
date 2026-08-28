#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from grd.checkpoint import verify_manifest  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    errors = verify_manifest(args.checkpoint)
    if errors:
        raise SystemExit("\n".join(errors))
    print("checkpoint manifest verified")


if __name__ == "__main__":
    main()
