#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
# Author: robot01-kannalakshmanan

import argparse
import copy
import json
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Cosmos Transfer2.5 JSON inputs and save local MP4s")
    parser.add_argument("--transfer-root", type=Path, required=True, help="Path to local cosmos-transfer2.5 repo")
    parser.add_argument(
        "--input-json",
        type=Path,
        nargs="*",
        default=[],
        help="Transfer input JSON file(s). Can be combined with --input-dir.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Directory containing Transfer input JSONs (*.json)",
    )
    parser.add_argument(
        "--run-output-root",
        type=Path,
        default=Path("scripts/examples/laundry-mvp/outputs/transfer_runs"),
        help="Intermediate per-run output root",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("scripts/examples/laundry-mvp/generated_videos/transfer_mock"),
        help="Final local MP4 destination directory",
    )
    parser.add_argument("--python-bin", default="python", help="Python executable")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate even if output MP4 already exists")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing")
    return parser.parse_args()


def collect_input_jsons(args: argparse.Namespace) -> List[Path]:
    paths = set(Path(p).resolve() for p in args.input_json)
    if args.input_dir is not None:
        for path in sorted(args.input_dir.glob("*.json")):
            paths.add(path.resolve())
    ordered = sorted(paths)
    if not ordered:
        raise ValueError("No input JSON files found. Pass --input-json and/or --input-dir.")
    return ordered


def pick_generated_mp4(output_dir: Path) -> Path:
    candidates = sorted(output_dir.rglob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not candidates:
        raise FileNotFoundError(f"No MP4 produced under {output_dir}")
    return candidates[0]


def run(cmd: List[str], dry_run: bool) -> None:
    print("+", " ".join(cmd))
    if not dry_run:
        subprocess.run(cmd, check=True)


def main() -> None:
    args = parse_args()
    transfer_root = args.transfer_root.resolve()
    inference_py = transfer_root / "examples" / "inference.py"
    if not inference_py.exists():
        raise FileNotFoundError(f"Transfer inference entrypoint not found: {inference_py}")

    inputs = collect_input_jsons(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.run_output_root.mkdir(parents=True, exist_ok=True)

    results: List[Dict[str, str]] = []
    for input_json in inputs:
        payload = json.loads(input_json.read_text(encoding="utf-8"))
        name = str(payload.get("name") or input_json.stem)
        run_output_dir = args.run_output_root / name
        final_video = args.output_dir / f"{name}.mp4"

        if final_video.exists() and not args.overwrite:
            print(f"Skipping existing local video: {final_video}")
            results.append({"input_json": str(input_json), "final_video": str(final_video), "status": "skipped"})
            continue

        local_payload = copy.deepcopy(payload)
        staged_local_json = args.run_output_root / f"{name}.local.json"
        staged_local_json.parent.mkdir(parents=True, exist_ok=True)
        staged_local_json.write_text(
            json.dumps(local_payload, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )

        cmd = [
            args.python_bin,
            str(inference_py),
            "--input-files",
            str(staged_local_json),
            "--output-dir",
            str(run_output_dir),
        ]
        run(cmd, args.dry_run)

        if args.dry_run:
            results.append({"input_json": str(input_json), "final_video": str(final_video), "status": "dry_run"})
            continue

        generated_mp4 = pick_generated_mp4(run_output_dir)
        shutil.copy2(generated_mp4, final_video)
        print(f"Saved local video: {final_video}")
        results.append(
            {
                "input_json": str(input_json),
                "generated_mp4": str(generated_mp4),
                "final_video": str(final_video),
                "status": "ok",
            }
        )

    print(json.dumps({"count": len(results), "results": results}, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
