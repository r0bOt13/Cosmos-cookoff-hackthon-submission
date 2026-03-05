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
        description="Build base episode manifest JSONL for Transfer jobs from a local video folder + HF prefix"
    )
    parser.add_argument("--local-dir", type=Path, required=True, help="Local folder containing source videos")
    parser.add_argument("--repo-id", required=True, help="HF dataset repo id, e.g. user/laundry-seed-videos")
    parser.add_argument("--hf-prefix", default="", help="Path prefix in HF dataset repo")
    parser.add_argument("--hf-revision", default="main", help="HF revision (default: main)")
    parser.add_argument("--recursive", action="store_true", help="Recursively scan local-dir")
    parser.add_argument("--extensions", default=".mp4", help="Comma-separated video extensions")
    parser.add_argument("--output-jsonl", type=Path, required=True, help="Output base episode JSONL")
    return parser.parse_args()


def scan_files(local_dir: Path, extensions: List[str], recursive: bool) -> List[Path]:
    iterator = local_dir.rglob("*") if recursive else local_dir.glob("*")
    ext_set = {e.lower().strip() for e in extensions if e.strip()}
    files = [path for path in iterator if path.is_file() and path.suffix.lower() in ext_set]
    return sorted(files)


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")


def hf_resolve_url(repo_id: str, revision: str, video_path: str) -> str:
    cleaned = video_path.lstrip("/")
    return f"https://huggingface.co/datasets/{repo_id}/resolve/{revision}/{cleaned}"


def main() -> None:
    args = parse_args()
    local_dir = args.local_dir.resolve()
    if not local_dir.exists():
        raise FileNotFoundError(f"local-dir not found: {local_dir}")

    exts = [part.strip() for part in args.extensions.split(",")]
    files = scan_files(local_dir, exts, args.recursive)
    if not files:
        raise ValueError(f"No matching files found in {local_dir} for extensions={exts}")

    rows: List[Dict[str, Any]] = []
    for idx, path in enumerate(files, start=1):
        rel_path = path.relative_to(local_dir).as_posix()
        remote_path = "/".join([p.strip("/") for p in [args.hf_prefix, rel_path] if p]).strip("/")
        episode_id = path.stem
        rows.append(
            {
                "episode_id": episode_id,
                "video_uri": hf_resolve_url(args.repo_id, args.hf_revision, remote_path),
                "state_path": f"placeholder/states/{episode_id}.npz",
                "action_path": f"placeholder/actions/{episode_id}.npz",
                "sim_seed": idx,
                "success_flag": True,
            }
        )

    write_jsonl(args.output_jsonl, rows)
    print(f"Wrote {len(rows)} base episodes to {args.output_jsonl}")


if __name__ == "__main__":
    main()
