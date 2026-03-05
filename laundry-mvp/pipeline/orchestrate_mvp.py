# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
# Author: robot01-kannalakshmanan

import argparse
import subprocess
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run laundry MVP pipeline stages")
    parser.add_argument("--input-jsonl", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true", help="Dry-run Reason2 stage")
    parser.add_argument("--endpoint", default="")
    parser.add_argument("--api-key", default="")
    parser.add_argument("--model", default="nvidia/Cosmos-Reason2-8B")
    return parser.parse_args()


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    args = parse_args()
    base = Path("scripts/examples/laundry-mvp")
    args.work_dir.mkdir(parents=True, exist_ok=True)

    transfer_jobs = args.work_dir / "transfer_jobs.jsonl"
    curated = args.work_dir / "curated.jsonl"
    manifests = args.work_dir / "manifests"

    run(
        [
            "python",
            str(base / "pipeline" / "build_transfer_jobs.py"),
            "--input-jsonl",
            str(args.input_jsonl),
            "--style-presets",
            str(base / "configs/transfer_style_presets.json"),
            "--output-jsonl",
            str(transfer_jobs),
        ]
    )

    reason_cmd = [
        "python",
        str(base / "curation" / "reason2_curate.py"),
        "--input-jsonl",
        str(args.input_jsonl),
        "--prompt-file",
        str(base / "prompts/reason2_laundry_curation_prompt.txt"),
        "--output-jsonl",
        str(curated),
        "--model",
        args.model,
    ]
    if args.dry_run:
        reason_cmd.append("--dry-run")
    else:
        reason_cmd.extend(["--endpoint", args.endpoint, "--api-key", args.api_key])
    run(reason_cmd)

    run(
        [
            "python",
            str(base / "pipeline" / "build_training_manifest.py"),
            "--input-jsonl",
            str(curated),
            "--output-dir",
            str(manifests),
        ]
    )

    print("Pipeline completed")
    print(f"Transfer jobs: {transfer_jobs}")
    print(f"Curated episodes: {curated}")
    print(f"Training manifests: {manifests}")


if __name__ == "__main__":
    main()
