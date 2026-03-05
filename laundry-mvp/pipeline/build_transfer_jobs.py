# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
# Author: robot01-kannalakshmanan

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Transfer 2.5 augmentation jobs for laundry MVP")
    parser.add_argument("--input-jsonl", type=Path, required=True, help="Base episode manifest JSONL")
    parser.add_argument(
        "--style-presets", type=Path, required=True, help="JSON list of transfer style presets"
    )
    parser.add_argument("--output-jsonl", type=Path, required=True, help="Output transfer jobs JSONL")
    parser.add_argument("--seed", type=int, default=1, help="Seed used for transfer generation")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_episodes = load_jsonl(args.input_jsonl)

    with args.style_presets.open("r", encoding="utf-8") as f:
        presets = json.load(f)

    jobs: List[Dict[str, Any]] = []
    for episode in base_episodes:
        episode_id = episode["episode_id"]
        for preset in presets:
            jobs.append(
                {
                    "job_id": f"{episode_id}__{preset['preset_name']}",
                    "source_episode_id": episode_id,
                    "source_video_uri": episode["video_uri"],
                    "seed": args.seed,
                    "transfer_config": {
                        "guidance": preset["guidance"],
                        "edge": {"control_weight": preset["edge_weight"]},
                        "vis": {"control_weight": preset["vis_weight"]},
                        "prompt": preset["prompt"],
                    },
                }
            )

    write_jsonl(args.output_jsonl, jobs)
    print(f"Wrote {len(jobs)} transfer jobs to {args.output_jsonl}")


if __name__ == "__main__":
    main()
