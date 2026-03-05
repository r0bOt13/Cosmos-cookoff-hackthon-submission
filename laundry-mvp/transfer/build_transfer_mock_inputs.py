#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
# Author: robot01-kannalakshmanan

import argparse
import json
from pathlib import Path
from typing import Dict, List


MOCK_PRESETS: List[Dict[str, object]] = [
    {
        "preset_name": "bright_modern_laundry",
        "guidance": 3,
        "edge_weight": 1.0,
        "vis_weight": 0.25,
        "prompt": (
            "A photorealistic modern laundry room with bright neutral daylight, clean white appliances, "
            "and tidy countertops. Keep robot embodiment, cloth motion, timing, and camera trajectory unchanged."
        ),
    },
    {
        "preset_name": "warm_evening_laundry",
        "guidance": 3,
        "edge_weight": 1.0,
        "vis_weight": 0.20,
        "prompt": (
            "A realistic laundry room in warm late-evening indoor lighting with amber highlights and soft shadows. "
            "Preserve all robot-object interactions and exact motion sequence from the source video."
        ),
    },
    {
        "preset_name": "industrial_utility_room",
        "guidance": 3,
        "edge_weight": 1.0,
        "vis_weight": 0.35,
        "prompt": (
            "A realistic industrial utility-room laundry setting with concrete floor, metal shelving, and practical fixtures. "
            "Keep geometry, motion, and temporal ordering identical to the source."
        ),
    },
    {
        "preset_name": "cool_fluorescent_night",
        "guidance": 3,
        "edge_weight": 1.0,
        "vis_weight": 0.20,
        "prompt": (
            "A realistic laundry room under cool fluorescent nighttime lighting with mild glare and harder contrast. "
            "Do not alter robot kinematics, cloth path, or camera motion."
        ),
    },
    {
        "preset_name": "sunlit_window_shadows",
        "guidance": 3,
        "edge_weight": 1.0,
        "vis_weight": 0.25,
        "prompt": (
            "A realistic daytime laundry room with sunlight through side windows, soft natural shadows, and subtle reflections. "
            "Maintain the same robot body structure and exact action sequence."
        ),
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build 5 mock Cosmos Transfer2.5 input JSONs for one source video"
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--source-video", type=Path, help="Local source MP4 path")
    src.add_argument("--source-video-url", help="Remote source MP4 URL (e.g., HF resolve URL)")
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where Transfer input JSONs are written",
    )
    parser.add_argument("--seed", type=int, default=1, help="Base random seed")
    parser.add_argument(
        "--name-prefix",
        default="laundry_transfer_mock",
        help="Prefix for generated job names",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_video_ref: str
    if args.source_video_url:
        source_video_ref = str(args.source_video_url)
    else:
        source_video = args.source_video.resolve()
        if not source_video.exists():
            raise FileNotFoundError(f"source video not found: {source_video}")
        source_video_ref = str(source_video)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []
    for idx, preset in enumerate(MOCK_PRESETS, start=1):
        name = f"{args.name_prefix}_{idx:02d}_{preset['preset_name']}"
        payload = {
            "name": name,
            "video_path": source_video_ref,
            "guidance": preset["guidance"],
            "seed": int(args.seed) + (idx - 1),
            "edge": {"control_weight": preset["edge_weight"]},
            "vis": {"control_weight": preset["vis_weight"]},
            "prompt": preset["prompt"],
        }
        out_json = args.output_dir / f"{name}.json"
        out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
        written.append(out_json)

    summary = {
        "source_video": source_video_ref,
        "count": len(written),
        "output_dir": str(args.output_dir),
        "json_files": [str(p) for p in written],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
