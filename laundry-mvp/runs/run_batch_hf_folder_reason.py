#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
# Author: robot01-kannalakshmanan

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Reason2 curation for videos in a local folder or directly from an HF dataset prefix"
    )
    parser.add_argument("--repo-id", required=True, help="HF dataset repo id, e.g. user/laundry-seed-videos")
    parser.add_argument("--local-dir", type=Path, default=None, help="Local folder containing videos to process")
    parser.add_argument(
        "--from-hf",
        action="store_true",
        help="List videos directly from HF dataset repo (uses --hf-prefix and --hf-revision)",
    )
    parser.add_argument("--hf-prefix", default="", help="Optional path prefix inside HF dataset repo")
    parser.add_argument("--hf-revision", default="main")
    parser.add_argument("--recursive", action="store_true", help="Recursively scan local-dir")
    parser.add_argument("--extensions", default=".mp4", help="Comma-separated video extensions")
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("scripts/examples/laundry-mvp/outputs/reason_batch"),
        help="Output folder for batch artifacts",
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
    parser.add_argument("--min-quality", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def scan_files(local_dir: Path, extensions: List[str], recursive: bool) -> List[Path]:
    iterator = local_dir.rglob("*") if recursive else local_dir.glob("*")
    ext_set = {e.lower().strip() for e in extensions}
    files = [path for path in iterator if path.is_file() and path.suffix.lower() in ext_set]
    return sorted(files)


def list_hf_files(repo_id: str, prefix: str, revision: str, extensions: List[str]) -> List[str]:
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise RuntimeError("Missing dependency huggingface_hub for --from-hf mode") from exc

    api = HfApi()
    all_files = api.list_repo_files(repo_id=repo_id, repo_type="dataset", revision=revision)
    ext_set = {e.lower().strip() for e in extensions}
    cleaned_prefix = prefix.strip("/")
    files: List[str] = []
    for path in all_files:
        normalized = path.strip("/")
        if cleaned_prefix and not normalized.startswith(cleaned_prefix + "/"):
            continue
        if Path(normalized).suffix.lower() not in ext_set:
            continue
        files.append(normalized)
    return sorted(files)


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_hf_resolve_url(repo_id: str, video_path: str, revision: str) -> str:
    cleaned = video_path.lstrip("/")
    return f"https://huggingface.co/datasets/{repo_id}/resolve/{revision}/{cleaned}"


def step_success(reason2_score: Dict[str, Any], step: str) -> bool:
    return bool(reason2_score.get("step_segments", {}).get(step, {}).get("success", False))


def classify_row(row: Dict[str, Any], min_quality: int) -> Dict[str, Any]:
    reason = row.get("reason2_score", {})
    quality = int(reason.get("quality_score", 0))
    keep = bool(reason.get("keep", False))
    step_ok = {
        "pick_clothes": step_success(reason, "pick_clothes"),
        "load_washer": step_success(reason, "load_washer"),
        "start_washer": step_success(reason, "start_washer"),
    }
    all_steps = all(step_ok.values())
    usable = keep and quality >= min_quality and all_steps
    if usable:
        category = "usable_e2e"
    elif keep:
        category = "keep_but_not_e2e"
    else:
        category = "reject"
    return {
        "episode_id": row.get("episode_id"),
        "video_uri": row.get("video_uri"),
        "quality_score": quality,
        "model_keep": keep,
        "step_success": step_ok,
        "failure_tags": reason.get("failure_tags", []),
        "reason_summary": str(reason.get("summary", "")),
        "usable": usable,
        "usability_category": category,
    }


def run(cmd: List[str]) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    args = parse_args()
    if not args.dry_run and (not args.endpoint or not args.api_key):
        raise ValueError("--endpoint and --api-key (or env vars) are required unless --dry-run is used")

    extensions = [part.strip() for part in args.extensions.split(",") if part.strip()]
    manifest_rows: List[Dict[str, Any]] = []
    if args.from_hf:
        hf_files = list_hf_files(
            repo_id=args.repo_id,
            prefix=args.hf_prefix,
            revision=args.hf_revision,
            extensions=extensions,
        )
        if not hf_files:
            raise ValueError(f"No matching HF files found for repo={args.repo_id}, prefix='{args.hf_prefix}'")
        for remote_path in hf_files:
            episode_id = Path(remote_path).stem
            manifest_rows.append(
                {
                    "episode_id": episode_id,
                    "video_uri": build_hf_resolve_url(
                        repo_id=args.repo_id,
                        video_path=remote_path,
                        revision=args.hf_revision,
                    ),
                    "state_path": f"placeholder/states/{episode_id}.npz",
                    "action_path": f"placeholder/actions/{episode_id}.npz",
                    "sim_seed": 0,
                    "success_flag": True,
                }
            )
    else:
        if args.local_dir is None:
            raise ValueError("--local-dir is required unless --from-hf is set")
        local_dir: Path = args.local_dir.resolve()
        if not local_dir.exists():
            raise FileNotFoundError(f"Local folder not found: {local_dir}")

        files = scan_files(local_dir=local_dir, extensions=extensions, recursive=args.recursive)
        if not files:
            raise ValueError(f"No matching files found in {local_dir}")

        for path in files:
            rel_path = path.relative_to(local_dir).as_posix()
            remote_path = "/".join([p.strip("/") for p in [args.hf_prefix, rel_path] if p]).strip("/")
            episode_id = Path(rel_path).stem
            manifest_rows.append(
                {
                    "episode_id": episode_id,
                    "video_uri": build_hf_resolve_url(
                        repo_id=args.repo_id,
                        video_path=remote_path,
                        revision=args.hf_revision,
                    ),
                    "state_path": f"placeholder/states/{episode_id}.npz",
                    "action_path": f"placeholder/actions/{episode_id}.npz",
                    "sim_seed": 0,
                    "success_flag": True,
                }
            )

    args.work_dir.mkdir(parents=True, exist_ok=True)
    manifest_jsonl = args.work_dir / "episodes.jsonl"
    curated_jsonl = args.work_dir / "curated.jsonl"
    categorized_jsonl = args.work_dir / "categorized.jsonl"
    summary_json = args.work_dir / "summary.json"

    write_jsonl(manifest_jsonl, manifest_rows)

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

    curated_rows = load_jsonl(curated_jsonl)
    categorized_rows = [classify_row(row=row, min_quality=args.min_quality) for row in curated_rows]
    write_jsonl(categorized_jsonl, categorized_rows)

    summary = {
        "total": len(categorized_rows),
        "usable_e2e": sum(1 for r in categorized_rows if r["usability_category"] == "usable_e2e"),
        "keep_but_not_e2e": sum(1 for r in categorized_rows if r["usability_category"] == "keep_but_not_e2e"),
        "reject": sum(1 for r in categorized_rows if r["usability_category"] == "reject"),
        "min_quality": args.min_quality,
        "files": {
            "manifest_jsonl": str(manifest_jsonl),
            "curated_jsonl": str(curated_jsonl),
            "categorized_jsonl": str(categorized_jsonl),
        },
    }
    summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=True), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
