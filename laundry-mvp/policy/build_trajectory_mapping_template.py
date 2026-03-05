#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
# Author: robot01-kannalakshmanan

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build editable trajectory mapping template from missing_trajectories JSONL")
    parser.add_argument("--input-jsonl", type=Path, required=True, help="missing_trajectories.jsonl path")
    parser.add_argument("--output-json", type=Path, required=True, help="Output mapping JSON path")
    return parser.parse_args()


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    args = parse_args()
    rows = load_jsonl(args.input_jsonl)

    mapping = {
        "notes": [
            "Fill state_path and action_path with real local trajectory files for each episode_id.",
            "Paths should point to local .npz files accessible from the training/export machine.",
        ],
        "episodes": {},
    }

    for row in rows:
        ep = str(row.get("episode_id", "")).strip()
        if not ep:
            continue
        if ep in mapping["episodes"]:
            continue
        mapping["episodes"][ep] = {
            "state_path": "",
            "action_path": "",
            "split": row.get("split", ""),
            "source_video_uri": row.get("source_video_uri", row.get("video_uri", "")),
        }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(mapping, indent=2, ensure_ascii=True), encoding="utf-8")

    print(
        json.dumps(
            {
                "input_rows": len(rows),
                "episodes": len(mapping["episodes"]),
                "output_json": str(args.output_json),
            },
            indent=2,
            ensure_ascii=True,
        )
    )


if __name__ == "__main__":
    main()
