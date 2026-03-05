#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
# Author: robot01-kannalakshmanan

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Export laundry manifests into a Cosmos-Policy-bridge dataset with split JSONLs and "
            "trajectory-readiness diagnostics"
        )
    )
    parser.add_argument("--manifest-dir", type=Path, required=True, help="Directory containing train/val/test JSONL")
    parser.add_argument("--policy-tasks-jsonl", type=Path, required=True, help="Output from reason_to_policy_real_robot.py")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output dataset directory")
    parser.add_argument(
        "--task-text",
        default="Perform laundry task: pick_clothes, load_washer, start_washer.",
        help="Instruction text attached to each exported sample",
    )
    parser.add_argument(
        "--strict-real-trajectories",
        action="store_true",
        help="Fail if any exported row still has placeholder or missing local trajectory paths",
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


def is_placeholder_path(path_value: str) -> bool:
    return path_value.strip().startswith("placeholder/")


def path_status(path_value: str) -> Tuple[bool, str]:
    if not path_value:
        return False, "empty_path"
    if is_placeholder_path(path_value):
        return False, "placeholder_path"
    if "://" in path_value:
        return True, "remote_path"
    path = Path(path_value)
    if path.exists():
        return True, "local_exists"
    return False, "local_missing"


def step_success_map(row: Dict[str, Any]) -> Dict[str, bool]:
    score = row.get("reason2_score", {})
    seg = score.get("step_segments", {})
    return {
        "pick_clothes": bool(seg.get("pick_clothes", {}).get("success", False)),
        "load_washer": bool(seg.get("load_washer", {}).get("success", False)),
        "start_washer": bool(seg.get("start_washer", {}).get("success", False)),
    }


def build_row(
    manifest_row: Dict[str, Any],
    split: str,
    task_text: str,
    task_by_episode: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    episode_id = str(manifest_row.get("episode_id", ""))
    state_path = str(manifest_row.get("state_path", ""))
    action_path = str(manifest_row.get("action_path", ""))

    state_ready, state_status = path_status(state_path)
    action_ready, action_status = path_status(action_path)

    task_row = task_by_episode.get(episode_id, {})
    real_robot_task = str(task_row.get("real_robot_task", "unknown"))
    if real_robot_task == "collect_real_robot_imitation_trajectory":
        policy_role = "imitation"
        policy_weight = 1.0
    elif real_robot_task == "collect_targeted_recovery_demonstration":
        policy_role = "recovery"
        policy_weight = 0.5
    else:
        policy_role = "unknown"
        policy_weight = 0.25

    steps = step_success_map(manifest_row)
    all_steps_success = all(steps.values())

    return {
        "episode_id": episode_id,
        "split": split,
        "task_text": task_text,
        "video_uri": manifest_row.get("video_uri", ""),
        "state_path": state_path,
        "action_path": action_path,
        "trajectory_ready": bool(state_ready and action_ready),
        "trajectory_issues": [state_status, action_status],
        "quality_score": int(manifest_row.get("reason2_score", {}).get("quality_score", 0)),
        "value_target": float(manifest_row.get("value_target", 0.0)),
        "step_success": steps,
        "all_steps_success": all_steps_success,
        "real_robot_task": real_robot_task,
        "policy_role": policy_role,
        "policy_weight": policy_weight,
        "failure_tags": manifest_row.get("reason2_score", {}).get("failure_tags", []),
        "reason_summary": manifest_row.get("reason2_score", {}).get("summary", ""),
        "source_video_uri": task_row.get("source_video_uri", manifest_row.get("video_uri", "")),
    }


def main() -> None:
    args = parse_args()
    splits = ["train", "val", "test"]

    policy_rows = load_jsonl(args.policy_tasks_jsonl)
    policy_by_episode = {str(row.get("episode_id", "")): row for row in policy_rows if row.get("episode_id")}

    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_rows: List[Dict[str, Any]] = []
    missing_rows: List[Dict[str, Any]] = []
    split_counts: Dict[str, int] = {"train": 0, "val": 0, "test": 0}

    for split in splits:
        in_path = args.manifest_dir / f"{split}.jsonl"
        if not in_path.exists():
            raise FileNotFoundError(f"Missing split file: {in_path}")

        split_rows = load_jsonl(in_path)
        export_rows = [
            build_row(manifest_row=row, split=split, task_text=args.task_text, task_by_episode=policy_by_episode)
            for row in split_rows
        ]
        write_jsonl(args.output_dir / f"{split}.jsonl", export_rows)

        split_counts[split] = len(export_rows)
        all_rows.extend(export_rows)
        missing_rows.extend([row for row in export_rows if not row.get("trajectory_ready", False)])

    write_jsonl(args.output_dir / "dataset_all.jsonl", all_rows)
    write_jsonl(args.output_dir / "missing_trajectories.jsonl", missing_rows)

    summary = {
        "manifest_dir": str(args.manifest_dir),
        "policy_tasks_jsonl": str(args.policy_tasks_jsonl),
        "output_dir": str(args.output_dir),
        "total_rows": len(all_rows),
        "split_counts": split_counts,
        "trajectory_ready": len(all_rows) - len(missing_rows),
        "trajectory_missing_or_placeholder": len(missing_rows),
        "strict_real_trajectories": args.strict_real_trajectories,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=True), encoding="utf-8")

    if args.strict_real_trajectories and missing_rows:
        raise ValueError(
            "Found rows with missing/placeholder trajectories. See "
            f"{args.output_dir / 'missing_trajectories.jsonl'}"
        )

    print(json.dumps(summary, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
