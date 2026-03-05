#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
# Author: robot01-kannalakshmanan

"""
Convert laundry policy bridge JSONL rows into an ALOHA-style Cosmos Policy dataset layout.

Output structure:
  <output_dir>/
    train/
      episode_0.hdf5
      episode_0_cam_high.mp4
      episode_0_cam_left_wrist.mp4
      episode_0_cam_right_wrist.mp4
      ...
    val/
      episode_0.hdf5
      ...
    conversion_summary.json
    conversion_failures.jsonl

This converter expects real trajectory files to exist in each row:
- state_path: npz with qpos/proprio-like arrays
- action_path: npz with action arrays
"""

import argparse
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import h5py
import numpy as np


@dataclass
class ConversionFailure:
    episode_id: str
    split: str
    reason: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert laundry bridge JSONL to ALOHA-style HDF5 dataset")
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Directory containing train/val/test JSONL from export_cosmos_policy_dataset.py",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Destination dataset directory",
    )
    parser.add_argument(
        "--include-test-in-val",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Merge test split into val split (default: true)",
    )
    parser.add_argument(
        "--skip-unready",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip rows with missing/placeholder trajectories instead of failing",
    )
    parser.add_argument(
        "--state-keys",
        default="qpos,proprio,state,states",
        help="Comma-separated state npz key priority list",
    )
    parser.add_argument(
        "--action-keys",
        default="action,actions",
        help="Comma-separated action npz key priority list",
    )
    parser.add_argument(
        "--video-source-key",
        default="video_uri",
        choices=["video_uri", "source_video_uri"],
        help="Which JSONL field should be used as source video path/URI",
    )
    parser.add_argument(
        "--copy-videos",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Copy source videos into output split folders. If false, attempt symlink.",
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


def path_is_local_file(path_or_uri: str) -> bool:
    if not path_or_uri:
        return False
    if "://" in path_or_uri:
        return False
    return Path(path_or_uri).is_file()


def pick_npz_array(npz_path: Path, preferred_keys: List[str]) -> np.ndarray:
    with np.load(npz_path) as obj:
        for key in preferred_keys:
            if key in obj:
                arr = np.asarray(obj[key])
                if arr.ndim == 1:
                    arr = arr[:, None]
                if arr.ndim != 2:
                    raise ValueError(f"{npz_path}: key '{key}' must be 2D, got shape {arr.shape}")
                return arr.astype(np.float32)

        available = sorted(obj.files)
    raise KeyError(f"No matching keys in {npz_path}. preferred={preferred_keys}, available={available}")


def fit_dim(x: np.ndarray, target_dim: int) -> np.ndarray:
    curr = x.shape[1]
    if curr == target_dim:
        return x
    if curr > target_dim:
        return x[:, :target_dim]
    pad = np.zeros((x.shape[0], target_dim - curr), dtype=x.dtype)
    return np.concatenate([x, pad], axis=1)


def relative_action(actions: np.ndarray) -> np.ndarray:
    out = np.zeros_like(actions)
    if len(actions) >= 2:
        out[:-1] = actions[1:] - actions[:-1]
        out[-1] = out[-2]
    return out


def write_episode_hdf5(
    path: Path,
    qpos: np.ndarray,
    qvel: np.ndarray,
    effort: np.ndarray,
    actions: np.ndarray,
    video_paths: Dict[str, str],
) -> None:
    episode_len = int(actions.shape[0])
    rel_actions = relative_action(actions)

    with h5py.File(path, "w") as root:
        root.attrs["sim"] = True

        obs = root.create_group("observations")
        obs.create_dataset("qpos", data=qpos)
        obs.create_dataset("qvel", data=qvel)
        obs.create_dataset("effort", data=effort)

        vp = obs.create_group("video_paths")
        for cam_name, rel_path in video_paths.items():
            vp.create_dataset(cam_name, data=rel_path.encode("utf-8"))

        root.create_dataset("action", data=actions)
        root.create_dataset("relative_action", data=rel_actions)
        root.attrs["episode_len"] = episode_len


def materialize_video(source_path: Path, target_path: Path, copy_videos: bool) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if target_path.exists():
        return

    if copy_videos:
        shutil.copy2(source_path, target_path)
        return

    try:
        target_path.symlink_to(source_path.resolve())
    except OSError:
        shutil.copy2(source_path, target_path)


def main() -> None:
    args = parse_args()
    state_keys = [k.strip() for k in args.state_keys.split(",") if k.strip()]
    action_keys = [k.strip() for k in args.action_keys.split(",") if k.strip()]

    if not state_keys or not action_keys:
        raise ValueError("--state-keys and --action-keys must not be empty")

    train_rows = load_jsonl(args.input_dir / "train.jsonl") if (args.input_dir / "train.jsonl").exists() else []
    val_rows = load_jsonl(args.input_dir / "val.jsonl") if (args.input_dir / "val.jsonl").exists() else []
    test_rows = load_jsonl(args.input_dir / "test.jsonl") if (args.input_dir / "test.jsonl").exists() else []

    split_rows: Dict[str, List[Dict[str, Any]]] = {
        "train": train_rows,
        "val": list(val_rows),
    }
    if args.include_test_in_val:
        split_rows["val"].extend(test_rows)
    else:
        split_rows["test"] = test_rows

    failures: List[ConversionFailure] = []
    split_written: Dict[str, int] = {k: 0 for k in split_rows.keys()}

    for split, rows in split_rows.items():
        split_dir = args.output_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)
        out_index = 0

        for row in rows:
            episode_id = str(row.get("episode_id", ""))
            state_path = str(row.get("state_path", ""))
            action_path = str(row.get("action_path", ""))
            src_video = str(row.get(args.video_source_key, ""))

            if not episode_id:
                failures.append(ConversionFailure(episode_id="", split=split, reason="missing_episode_id"))
                continue

            if not path_is_local_file(state_path) or not path_is_local_file(action_path):
                msg = "missing_local_state_or_action"
                if args.skip_unready:
                    failures.append(ConversionFailure(episode_id=episode_id, split=split, reason=msg))
                    continue
                raise FileNotFoundError(f"{episode_id}: {msg} ({state_path}, {action_path})")

            if not path_is_local_file(src_video):
                msg = "video_not_local_file"
                if args.skip_unready:
                    failures.append(ConversionFailure(episode_id=episode_id, split=split, reason=msg))
                    continue
                raise FileNotFoundError(f"{episode_id}: {msg} ({src_video})")

            try:
                states = pick_npz_array(Path(state_path), state_keys)
                actions = pick_npz_array(Path(action_path), action_keys)
            except (KeyError, ValueError) as exc:
                if args.skip_unready:
                    failures.append(ConversionFailure(episode_id=episode_id, split=split, reason=str(exc)))
                    continue
                raise

            T = int(min(len(states), len(actions)))
            if T < 2:
                msg = f"insufficient_timesteps:{T}"
                if args.skip_unready:
                    failures.append(ConversionFailure(episode_id=episode_id, split=split, reason=msg))
                    continue
                raise ValueError(f"{episode_id}: {msg}")

            qpos = fit_dim(states[:T], 14)
            qvel = np.zeros_like(qpos)
            effort = np.zeros_like(qpos)
            action_14 = fit_dim(actions[:T], 14)

            ep_prefix = f"episode_{out_index}"
            cam_high = split_dir / f"{ep_prefix}_cam_high.mp4"
            cam_left = split_dir / f"{ep_prefix}_cam_left_wrist.mp4"
            cam_right = split_dir / f"{ep_prefix}_cam_right_wrist.mp4"

            source_video = Path(src_video)
            materialize_video(source_video, cam_high, args.copy_videos)
            materialize_video(source_video, cam_left, args.copy_videos)
            materialize_video(source_video, cam_right, args.copy_videos)

            hdf5_path = split_dir / f"{ep_prefix}.hdf5"
            write_episode_hdf5(
                path=hdf5_path,
                qpos=qpos,
                qvel=qvel,
                effort=effort,
                actions=action_14,
                video_paths={
                    "cam_high": cam_high.name,
                    "cam_left_wrist": cam_left.name,
                    "cam_right_wrist": cam_right.name,
                },
            )

            out_index += 1
            split_written[split] += 1

    failure_rows = [
        {"episode_id": f.episode_id, "split": f.split, "reason": f.reason}
        for f in failures
    ]
    write_jsonl(args.output_dir / "conversion_failures.jsonl", failure_rows)

    summary = {
        "input_dir": str(args.input_dir),
        "output_dir": str(args.output_dir),
        "include_test_in_val": args.include_test_in_val,
        "skip_unready": args.skip_unready,
        "video_source_key": args.video_source_key,
        "split_written": split_written,
        "failures": len(failures),
    }
    (args.output_dir / "conversion_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
