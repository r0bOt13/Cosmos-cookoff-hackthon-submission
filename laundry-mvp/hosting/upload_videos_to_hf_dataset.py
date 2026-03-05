#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
# Author: robot01-kannalakshmanan

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Upload local videos to a Hugging Face dataset repo and skip existing files"
    )
    parser.add_argument("--local-dir", type=Path, required=True, help="Folder containing generated videos")
    parser.add_argument("--repo-id", required=True, help="HF dataset repo id, e.g. user/dataset-name")
    parser.add_argument("--repo-type", default="dataset", choices=["dataset"], help="Repository type")
    parser.add_argument(
        "--path-in-repo",
        default="",
        help="Remote prefix in dataset repo (empty means repo root)",
    )
    parser.add_argument(
        "--extensions",
        default=".mp4",
        help="Comma-separated extensions to upload, e.g. .mp4,.mov",
    )
    parser.add_argument("--recursive", action="store_true", help="Recursively scan local-dir")
    parser.add_argument("--token", default="", help="HF token (or use HF_TOKEN/HUGGING_FACE_HUB_TOKEN env)")
    parser.add_argument("--create-repo", action="store_true", help="Create dataset repo if missing")
    parser.add_argument("--dry-run", action="store_true", help="Print planned uploads only")
    return parser.parse_args()


def normalized_token(arg_token: str) -> str:
    if arg_token:
        return arg_token
    return os.getenv("HF_TOKEN", "") or os.getenv("HUGGING_FACE_HUB_TOKEN", "")


def scan_files(local_dir: Path, extensions: List[str], recursive: bool) -> List[Path]:
    files: List[Path] = []
    iterator = local_dir.rglob("*") if recursive else local_dir.glob("*")
    ext_set = {e.lower().strip() for e in extensions}
    for path in iterator:
        if path.is_file() and path.suffix.lower() in ext_set:
            files.append(path)
    return sorted(files)


def main() -> None:
    args = parse_args()
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise ImportError("huggingface_hub is required. Install with: pip install huggingface_hub") from exc

    token = normalized_token(args.token)
    if not token:
        raise ValueError("Missing HF token. Pass --token or set HF_TOKEN/HUGGING_FACE_HUB_TOKEN.")

    local_dir = args.local_dir.resolve()
    if not local_dir.exists():
        raise FileNotFoundError(f"Local folder not found: {local_dir}")

    extensions = [part.strip() for part in args.extensions.split(",") if part.strip()]
    if not extensions:
        raise ValueError("No valid extensions provided")

    api = HfApi(token=token)
    if args.create_repo:
        api.create_repo(repo_id=args.repo_id, repo_type=args.repo_type, private=False, exist_ok=True)

    existing_remote = set(api.list_repo_files(repo_id=args.repo_id, repo_type=args.repo_type))
    local_files = scan_files(local_dir=local_dir, extensions=extensions, recursive=args.recursive)

    uploaded = 0
    skipped = 0
    plans: List[Dict[str, str]] = []

    for local_path in local_files:
        relative = local_path.relative_to(local_dir).as_posix()
        remote_path = "/".join([p.strip("/") for p in [args.path_in_repo, relative] if p]).strip("/")
        if remote_path in existing_remote:
            skipped += 1
            plans.append({"local": str(local_path), "remote": remote_path, "status": "skipped_exists"})
            continue

        plans.append({"local": str(local_path), "remote": remote_path, "status": "upload"})
        if not args.dry_run:
            api.upload_file(
                path_or_fileobj=str(local_path),
                path_in_repo=remote_path,
                repo_id=args.repo_id,
                repo_type=args.repo_type,
            )
        uploaded += 1

    summary = {
        "repo_id": args.repo_id,
        "local_dir": str(local_dir),
        "scanned": len(local_files),
        "uploaded": uploaded,
        "skipped_exists": skipped,
        "dry_run": args.dry_run,
        "results": plans,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
