#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
# Author: robot01-kannalakshmanan

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert Reason2 curation outputs into policy-facing real-robot data tasks"
    )
    parser.add_argument("--input-jsonl", type=Path, required=True, help="Reason-curated JSONL")
    parser.add_argument("--output-jsonl", type=Path, required=True, help="Policy task JSONL output")
    parser.add_argument(
        "--min-quality",
        type=int,
        default=4,
        help="Quality threshold for imitation-priority items",
    )
    return parser.parse_args()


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


def step_success(reason2_score: Dict[str, Any], step: str) -> bool:
    return bool(reason2_score.get("step_segments", {}).get(step, {}).get("success", False))


def recommendation(reason2_score: Dict[str, Any], min_quality: int) -> str:
    quality = int(reason2_score.get("quality_score", 0))
    all_steps = all(
        [
            step_success(reason2_score, "pick_clothes"),
            step_success(reason2_score, "load_washer"),
            step_success(reason2_score, "start_washer"),
        ]
    )
    if quality >= min_quality and all_steps:
        return "collect_real_robot_imitation_trajectory"
    return "collect_targeted_recovery_demonstration"


def build_policy_row(source_row: Dict[str, Any], min_quality: int) -> Dict[str, Any]:
    reason2_score = source_row.get("reason2_score", {})
    return {
        "episode_id": source_row.get("episode_id"),
        "source_video_uri": source_row.get("video_uri"),
        "quality_score": int(reason2_score.get("quality_score", 0)),
        "reason_summary": str(reason2_score.get("summary", "")),
        "failure_tags": reason2_score.get("failure_tags", []),
        "step_success": {
            "pick_clothes": step_success(reason2_score, "pick_clothes"),
            "load_washer": step_success(reason2_score, "load_washer"),
            "start_washer": step_success(reason2_score, "start_washer"),
        },
        "real_robot_task": recommendation(reason2_score=reason2_score, min_quality=min_quality),
        "operator_notes": [
            "Mirror the same scene setup in sim and real robot workspace before data collection.",
            "Capture synchronized robot observations/actions during execution for downstream policy learning.",
            "Policy weighting and ranking can be added later after enough converted trajectories are available.",
        ],
    }


def main() -> None:
    args = parse_args()
    rows = load_jsonl(args.input_jsonl)
    output_rows = [build_policy_row(source_row=row, min_quality=args.min_quality) for row in rows]
    write_jsonl(args.output_jsonl, output_rows)
    print(
        json.dumps(
            {
                "input_rows": len(rows),
                "output_rows": len(output_rows),
                "output_jsonl": str(args.output_jsonl),
            },
            indent=2,
            ensure_ascii=True,
        )
    )


if __name__ == "__main__":
    main()
