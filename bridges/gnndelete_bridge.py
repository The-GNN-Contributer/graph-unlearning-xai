#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Experimental official GNNDelete bridge.")
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--request-file", required=True)
    parser.add_argument("--artifact-file", required=True)
    return parser


def main() -> None:
    _ = build_parser().parse_args()
    raise RuntimeError(
        "The official GNNDelete node-classification repo is not yet exposed as a stable bridge in this package. "
    )


if __name__ == "__main__":
    main()
