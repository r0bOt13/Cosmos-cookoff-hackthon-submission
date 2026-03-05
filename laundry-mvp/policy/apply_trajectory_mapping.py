#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
# Author: robot01-kannalakshmanan

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apply state/action trajectory path mapping to policy dataset JSONLs")
    parser.add_argument("--input-dir", type=Path, required=True, help="Input dir with train/val/test/dataset_all JSONL")
    parser.add_argument("--mapping-json", type=Path, required=True, help="Mapping file from build_trajectory_mapping_template.py")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output dir for updated JSONLs")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail if episode_id from input is missing in mapping or mapped paths are empty",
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


def path_status(path_value: str) -> str:
    if not path_value:
        return "empty_path"
    if path_value.strip().startswith("placeholder/"):
        return "placeholder_path"
    if "://" in path_value:
        return "remote_path"
    if Path(path_value).exists():
        return "local_exists"
    return "local_missing"


def update_rows(rows: List[Dict[str, Any]], mapping: Dict[str, Any], strict: bool) -> List[Dict[str, Any]]:
    episodes = mapping.get("episodes", {})
    out: List[Dict[str, Any]] = []

    for row in rows:
        item = dict(row)
        ep = str(item.get("episode_id", ""))
        map_row = episodes.get(ep)
        if map_row is None:
            if strict:
                raise KeyError(f"Missing mapping for episode_id={ep}")
            out.append(item)
            continue

        state_path = str(map_row.get("state_path", "")).strip()
        action_path = str(map_row.get("action_path", "")).strip()
        if strict and (not state_path or not action_path):
            raise ValueError(f"Empty mapped path(s) for episode_id={ep}")

        if state_path:
            item["state_path"] = state_path
        if action_path:
            item["action_path"] = action_path

        state_s = path_status(str(item.get("state_path", "")))
        action_s = path_status(str(item.get("action_path", "")))
        item["trajectory_ready"] = state_s in {"local_exists", "remote_path"} and action_s in {
            "local_exists",
            "remote_path",
        }
        item["trajectory_issues"] = [state_s, action_s]
        out.append(item)

    return out


def main() -> None:
    args = parse_args()
    mapping = json.loads(args.mapping_json.read_text(encoding="utf-8"))

    filenames = ["train.jsonl", "val.jsonl", "test.jsonl", "dataset_all.jsonl"]
    written = 0

    for name in filenames:
        src = args.input_dir / name
        if not src.exists():
            continue
        rows = load_jsonl(src)
        updated = update_rows(rows, mapping=mapping, strict=args.strict)
        write_jsonl(args.output_dir / name, updated)
        written += 1

    print(
        json.dumps(
            {
                "input_dir": str(args.input_dir),
                "mapping_json": str(args.mapping_json),
                "output_dir": str(args.output_dir),
                "files_written": written,
            },
            indent=2,
            ensure_ascii=True,
        )
    )


if __name__ == "__main__":
    main()
