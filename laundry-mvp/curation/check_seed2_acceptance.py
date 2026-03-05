#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
# Author: robot01-kannalakshmanan

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check acceptance gate for 2-seed laundry batch")
    parser.add_argument(
        "--curated-jsonl",
        type=Path,
        default=Path("scripts/examples/laundry-mvp/outputs/pipeline_seed2_live/curated.jsonl"),
        help="Curated output from orchestrate_mvp.py",
    )
    parser.add_argument(
        "--min-quality",
        type=int,
        default=4,
        help="Minimum quality_score required for each seed",
    )
    return parser.parse_args()


def step_success(row: Dict[str, Any], step_name: str) -> bool:
    return bool(
        row.get("reason2_score", {})
        .get("step_segments", {})
        .get(step_name, {})
        .get("success", False)
    )


def main() -> None:
    args = parse_args()
    rows = load_jsonl(args.curated_jsonl)
    by_id = {row.get("episode_id"): row for row in rows}

    required = {"laundry_seed_01", "laundry_seed_02"}
    missing = sorted(seed_id for seed_id in required if seed_id not in by_id)
    if missing:
        print(f"FAIL: missing curated rows for {missing}", file=sys.stderr)
        sys.exit(1)

    failures: List[str] = []

    for seed_id in sorted(required):
        quality = int(by_id[seed_id].get("reason2_score", {}).get("quality_score", 0))
        if quality < args.min_quality:
            failures.append(f"{seed_id}: quality_score={quality} < {args.min_quality}")

    if not step_success(by_id["laundry_seed_01"], "pick_clothes"):
        failures.append("laundry_seed_01: pick_clothes.success != true")

    if not step_success(by_id["laundry_seed_02"], "load_washer"):
        failures.append("laundry_seed_02: load_washer.success != true")

    if not step_success(by_id["laundry_seed_02"], "start_washer"):
        failures.append("laundry_seed_02: start_washer.success != true")

    for seed_id in ["laundry_seed_01", "laundry_seed_02"]:
        score = by_id[seed_id].get("reason2_score", {})
        print(
            json.dumps(
                {
                    "episode_id": seed_id,
                    "quality_score": score.get("quality_score"),
                    "keep": score.get("keep"),
                    "pick_clothes": step_success(by_id[seed_id], "pick_clothes"),
                    "load_washer": step_success(by_id[seed_id], "load_washer"),
                    "start_washer": step_success(by_id[seed_id], "start_washer"),
                },
                ensure_ascii=True,
            )
        )

    if failures:
        print("FAIL: acceptance gate not met", file=sys.stderr)
        for item in failures:
            print(f"- {item}", file=sys.stderr)
        sys.exit(1)

    print("PASS: acceptance gate met")


if __name__ == "__main__":
    main()
