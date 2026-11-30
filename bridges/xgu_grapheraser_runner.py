#!/usr/bin/env python
from __future__ import annotations

import argparse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Experimental official GraphEraser bridge.")
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--request-file", required=True)
    parser.add_argument("--artifact-file", required=True)
    return parser


def main() -> None:
    _ = build_parser().parse_args()
    raise RuntimeError(
        "The official GraphEraser repo is not yet bridged in this package because its post-unlearning object is an aggregator over shard models, "
    )


if __name__ == "__main__":
    main()
