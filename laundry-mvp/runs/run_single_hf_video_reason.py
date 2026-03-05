#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
# Author: robot01-kannalakshmanan

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Any, Dict


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build HF video URL + run Reason2 curation for one video + save outputs"
    )
    parser.add_argument("--repo-id", required=True, help="HF dataset repo id, e.g. user/laundry-seed-videos")
    parser.add_argument(
        "--video-path",
        required=True,
        help="Path of video inside dataset repo, e.g. laundry_seed_01.mp4",
    )
    parser.add_argument("--hf-revision", default="main")
    parser.add_argument("--episode-id", default="", help="Optional episode id (defaults to video stem)")
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("scripts/examples/laundry-mvp/outputs/reason_single"),
        help="Output folder for manifest/curation artifacts",
    )
    parser.add_argument(
        "--prompt-file",
        type=Path,
        default=Path("scripts/examples/laundry-mvp/prompts/reason2_laundry_curation_prompt.txt"),
    )
    parser.add_argument("--model", default="nvidia/Cosmos-Reason2-8B")
    parser.add_argument("--endpoint", default=os.getenv("VLLM_ENDPOINT", ""))
    parser.add_argument("--api-key", default=os.getenv("VLLM_API_KEY", ""))
    parser.add_argument("--timeout-sec", type=int, default=120)
    parser.add_argument("--stream", action="store_true", help="Stream Reason2 output tokens live")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def write_jsonl(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=True) + "\n")


def build_hf_resolve_url(repo_id: str, video_path: str, revision: str) -> str:
    cleaned_path = video_path.lstrip("/")
    return f"https://huggingface.co/datasets/{repo_id}/resolve/{revision}/{cleaned_path}"


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    args = parse_args()
    if not args.dry_run and (not args.endpoint or not args.api_key):
        raise ValueError("--endpoint and --api-key (or env vars) are required unless --dry-run is used")

    args.work_dir.mkdir(parents=True, exist_ok=True)
    manifest_jsonl = args.work_dir / "single_episode.jsonl"
    curated_jsonl = args.work_dir / "curated.jsonl"
    reason_raw_json = args.work_dir / "reason2_output.json"

    video_uri = build_hf_resolve_url(repo_id=args.repo_id, video_path=args.video_path, revision=args.hf_revision)
    episode_id = args.episode_id or Path(args.video_path).stem
    row = {
        "episode_id": episode_id,
        "video_uri": video_uri,
        "state_path": f"placeholder/states/{episode_id}.npz",
        "action_path": f"placeholder/actions/{episode_id}.npz",
        "sim_seed": 0,
        "success_flag": True,
    }
    write_jsonl(manifest_jsonl, row)

    reason_cmd = [
        "python",
        "scripts/examples/laundry-mvp/curation/reason2_curate.py",
        "--input-jsonl",
        str(manifest_jsonl),
        "--prompt-file",
        str(args.prompt_file),
        "--output-jsonl",
        str(curated_jsonl),
        "--model",
        args.model,
        "--timeout-sec",
        str(args.timeout_sec),
    ]
    if args.stream:
        reason_cmd.append("--stream")
    if args.dry_run:
        reason_cmd.append("--dry-run")
    else:
        reason_cmd.extend(["--endpoint", args.endpoint, "--api-key", args.api_key])
    run(reason_cmd)

    curated_rows = []
    with curated_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                curated_rows.append(json.loads(line))
    if len(curated_rows) != 1:
        raise ValueError(f"Expected 1 curated row, found {len(curated_rows)}")

    reason_raw_json.write_text(
        json.dumps(curated_rows[0].get("reason2_score", {}), indent=2, ensure_ascii=True),
        encoding="utf-8",
    )

    print(f"HF video URL: {video_uri}")
    print(f"Manifest: {manifest_jsonl}")
    print(f"Curated output: {curated_jsonl}")
    print(f"Reason raw output: {reason_raw_json}")


if __name__ == "__main__":
    main()
