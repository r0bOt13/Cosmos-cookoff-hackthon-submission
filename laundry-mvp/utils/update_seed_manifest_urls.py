#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
# Author: robot01-kannalakshmanan

import argparse
import json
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


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fill seed video URLs in laundry manifest")
    parser.add_argument(
        "--input-jsonl",
        type=Path,
        default=Path("scripts/examples/laundry-mvp/data/base_episodes_generated_seeds.jsonl"),
    )
    parser.add_argument("--url-1", required=True, help="URL for laundry_seed_01")
    parser.add_argument("--url-2", required=True, help="URL for laundry_seed_02")
    parser.add_argument(
        "--output-jsonl",
        type=Path,
        default=None,
        help="Defaults to --input-jsonl (in-place update)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = args.output_jsonl or args.input_jsonl

    rows = load_jsonl(args.input_jsonl)
    if len(rows) != 2:
        raise ValueError(f"Expected exactly 2 seed rows, found {len(rows)}")

    replacements = {
        "laundry_seed_01": args.url_1,
        "laundry_seed_02": args.url_2,
    }

    seen = set()
    for row in rows:
        episode_id = row.get("episode_id", "")
        if episode_id in replacements:
            row["video_uri"] = replacements[episode_id]
            seen.add(episode_id)

    missing = set(replacements.keys()) - seen
    if missing:
        raise ValueError(f"Missing required episode_id entries: {sorted(missing)}")

    write_jsonl(output_path, rows)
    print(f"Updated seed manifest: {output_path}")


if __name__ == "__main__":
    main()
