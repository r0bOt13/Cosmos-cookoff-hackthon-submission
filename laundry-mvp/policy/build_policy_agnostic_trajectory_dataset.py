#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
# Author: robot01-kannalakshmanan

"""
Build a policy-agnostic trajectory dataset from split JSONLs.

Expected input JSONL rows include at least:
- episode_id
- split
- video_uri or source_video_uri
- state_path
- action_path
- quality_score / step_success / task labels (optional but preserved)

Output layout:
  <output_dir>/
    train/
      <episode_id>/
        video.mp4            (if local video source available)
        state.npz            (if local state path available)
        action.npz           (if local action path available)
        metadata.json
    val/
    test/
    dataset_index.jsonl
    missing_assets.jsonl
    summary.json
"""

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build policy-agnostic trajectory dataset")
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Input dir with train/val/test JSONL (e.g., outputs/policy_dataset/batchXX)",
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="Output trajectory dataset dir")
    parser.add_argument(
        "--video-key",
        default="source_video_uri",
        choices=["source_video_uri", "video_uri"],
        help="Preferred key for video source path/uri",
    )
    parser.add_argument(
        "--link-mode",
        default="symlink",
        choices=["symlink", "copy", "none"],
        help="How to materialize local assets into episode dirs",
    )
    parser.add_argument(
        "--skip-missing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip missing assets and emit missing report (default true)",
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


def is_remote(path_or_uri: str) -> bool:
    return "://" in path_or_uri


def local_file(path_or_uri: str) -> Optional[Path]:
    if not path_or_uri or is_remote(path_or_uri):
        return None
    p = Path(path_or_uri)
    return p if p.is_file() else None


def materialize_asset(src: Path, dst: Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        return
    if mode == "none":
        return
    if mode == "copy":
        shutil.copy2(src, dst)
        return
    try:
        dst.symlink_to(src.resolve())
    except OSError:
        shutil.copy2(src, dst)


def pick_video_source(row: Dict[str, Any], preferred_key: str) -> str:
    preferred = str(row.get(preferred_key, "")).strip()
    fallback_key = "video_uri" if preferred_key == "source_video_uri" else "source_video_uri"
    fallback = str(row.get(fallback_key, "")).strip()
    return preferred or fallback


def normalize_split(split: str) -> str:
    s = (split or "").strip().lower()
    if s in {"train", "val", "test"}:
        return s
    return "train"


def make_metadata(row: Dict[str, Any], split: str) -> Dict[str, Any]:
    return {
        "episode_id": row.get("episode_id", ""),
        "split": split,
        "task_text": row.get("task_text", ""),
        "real_robot_task": row.get("real_robot_task", ""),
        "policy_role": row.get("policy_role", ""),
        "policy_weight": row.get("policy_weight", 1.0),
        "quality_score": row.get("quality_score", 0),
        "value_target": row.get("value_target", 0.0),
        "step_success": row.get("step_success", {}),
        "all_steps_success": row.get("all_steps_success", False),
        "failure_tags": row.get("failure_tags", []),
        "reason_summary": row.get("reason_summary", ""),
        "video_uri": row.get("video_uri", ""),
        "source_video_uri": row.get("source_video_uri", ""),
        "state_path": row.get("state_path", ""),
        "action_path": row.get("action_path", ""),
    }


def main() -> None:
    args = parse_args()

    split_files = ["train.jsonl", "val.jsonl", "test.jsonl"]
    rows: List[Dict[str, Any]] = []
    for name in split_files:
        p = args.input_dir / name
        if p.exists():
            rows.extend(load_jsonl(p))

    if not rows:
        raise ValueError(f"No split JSONLs found in {args.input_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    index_rows: List[Dict[str, Any]] = []
    missing_rows: List[Dict[str, Any]] = []
    counts = {"total": 0, "ready": 0, "missing": 0}
    split_counts: Dict[str, int] = {"train": 0, "val": 0, "test": 0}

    for row in rows:
        counts["total"] += 1
        episode_id = str(row.get("episode_id", "")).strip()
        if not episode_id:
            missing_rows.append({"episode_id": "", "reason": "missing_episode_id"})
            counts["missing"] += 1
            continue

        split = normalize_split(str(row.get("split", "train")))
        split_counts[split] += 1

        episode_dir = args.output_dir / split / episode_id
        episode_dir.mkdir(parents=True, exist_ok=True)

        video_src_str = pick_video_source(row=row, preferred_key=args.video_key)
        state_src_str = str(row.get("state_path", "")).strip()
        action_src_str = str(row.get("action_path", "")).strip()

        video_src = local_file(video_src_str)
        state_src = local_file(state_src_str)
        action_src = local_file(action_src_str)

        problems: List[str] = []
        if video_src is None:
            problems.append("video_not_local")
        if state_src is None:
            problems.append("state_not_local")
        if action_src is None:
            problems.append("action_not_local")

        if problems and not args.skip_missing:
            raise FileNotFoundError(f"{episode_id}: missing assets: {','.join(problems)}")

        if not problems:
            materialize_asset(video_src, episode_dir / "video.mp4", args.link_mode)
            materialize_asset(state_src, episode_dir / "state.npz", args.link_mode)
            materialize_asset(action_src, episode_dir / "action.npz", args.link_mode)
            counts["ready"] += 1
        else:
            counts["missing"] += 1
            missing_rows.append(
                {
                    "episode_id": episode_id,
                    "split": split,
                    "problems": problems,
                    "video_source": video_src_str,
                    "state_path": state_src_str,
                    "action_path": action_src_str,
                }
            )

        metadata = make_metadata(row=row, split=split)
        (episode_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=True), encoding="utf-8")

        index_rows.append(
            {
                "episode_id": episode_id,
                "split": split,
                "episode_dir": str(episode_dir),
                "has_video": (episode_dir / "video.mp4").exists() or (episode_dir / "video.mp4").is_symlink(),
                "has_state": (episode_dir / "state.npz").exists() or (episode_dir / "state.npz").is_symlink(),
                "has_action": (episode_dir / "action.npz").exists() or (episode_dir / "action.npz").is_symlink(),
                "trajectory_ready": not problems,
            }
        )

    write_jsonl(args.output_dir / "dataset_index.jsonl", index_rows)
    write_jsonl(args.output_dir / "missing_assets.jsonl", missing_rows)

    summary = {
        "input_dir": str(args.input_dir),
        "output_dir": str(args.output_dir),
        "video_key": args.video_key,
        "link_mode": args.link_mode,
        "skip_missing": args.skip_missing,
        "counts": counts,
        "split_counts": split_counts,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=True), encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
